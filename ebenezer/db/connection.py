"""
SQLite WAL Connection Pool, Schema DDL, Migrations, System State & Source Flags.
"""

from contextlib import closing, contextmanager
from datetime import date, datetime, timezone
import hashlib, json, logging, math, numbers, os, re, sqlite3, threading, unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Mapping, Optional, Sequence, Set, Tuple, Union
from urllib.parse import parse_qs, urlparse
from urllib.request import url2pathname

from ebenezer.capex_engine import evaluate_capex_item_sinking_fund
from ebenezer.config import (
    ACCOUNT_TYPE_ROTH, APP_VERSION, BENEFICIARY_RULE_LIFETIME_STRETCH, BENEFICIARY_RULE_NONE,
    BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD, BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
    CALC_DEFAULT_CHANGE_CAP_LOWER, CALC_DEFAULT_CHANGE_CAP_UPPER, CALC_DEFAULT_SWR_ADJUSTMENT,
    CALC_DEFAULT_WITHDRAWAL_FLOOR, CALC_MAX_INFLATION_RATE, CALC_MIN_INFLATION_RATE,
    CANONICAL_SEED_CATEGORIES, CANONICAL_SEED_CATEGORY_MAP, CAPEX_FUNDING_QCD, CAPEX_FUNDING_STANDARD,
    DEFAULT_ACA_BENCHMARK_PREMIUM, DEFAULT_ASSET_LOCATION_MODE, DEFAULT_BOOTSTRAP_THRESHOLD_MONTHS,
    DEFAULT_DAILY_UPDATE_TIME, DEFAULT_DEFENSIVE_SWEEP_TICKER, DEFAULT_DO_CONVERSIONS,
    DEFAULT_ENABLE_SIMPLEFIN, DEFAULT_EXTEND_SALT_CAP, DEFAULT_EXTEND_SENIOR_BONUS,
    DEFAULT_FUTURE_STATE, DEFAULT_INFLATION_RATE, DEFAULT_INTRADAY_POLL_INTERVAL,
    DEFAULT_ITEMIZED_DEDUCTION_MODE, DEFAULT_JOINT_PAYCHECK_P1_SHARE_PCT, DEFAULT_LEGACY_TAX_RATE_DEC,
    DEFAULT_LOCAL_TAX_RATE_PCT, DEFAULT_MARKET_POLL_INTERVAL, DEFAULT_MC_RUNS,
    DEFAULT_OPTIMIZATION_GOAL, DEFAULT_PENSION_START_AGE, DEFAULT_PERSON_1_AGE, DEFAULT_PERSON_2_AGE,
    DEFAULT_PLAN_END_AGE, DEFAULT_PROJECTION_DOLLARS_MODE, DEFAULT_PROJECTION_POLL_INTERVAL,
    DEFAULT_RETIREMENT_AGE_USER, DEFAULT_RETIREMENT_PLANNING_MODE, DEFAULT_RETIREMENT_RETURN_BASIS,
    DEFAULT_RETIREMENT_SPEND_MODE, DEFAULT_SLIPPAGE_RATE_PCT, DEFAULT_SS_ANNUAL_FRA_P1,
    DEFAULT_SS_ANNUAL_FRA_P2, DEFAULT_SS_CLAIM_AGE, DEFAULT_STATE_CODE, DEFAULT_STATE_RATES_BY_CODE,
    DEFAULT_STATE_TAX_RATE_PCT, DEFAULT_SWR_TARGET_PCT, DEFAULT_TRACKED_MARKET_TICKERS,
    DEFAULT_USER_TIMEZONE, DecumulationKeys, ELIGIBLE_CAPEX_FUNDING_ACCOUNT_TYPES,
    ENTRY_SOURCE_DOWNLOADED, ENTRY_SOURCE_USER_ENTERED, FALLBACK_RISK_FREE_RATE,
    FLOW_GROUP_DISCRETIONARY, FLOW_GROUP_ESSENTIAL, INHERITABLE_ACCOUNT_TYPES,
    INTRADAY_POLL_INTERVALS, InvalidInputError, LEGACY_IMPORT_CATEGORY_ALIASES,
    LEGACY_SPEND_TIER_TO_FLOW_GROUP, PRIMARY_PORTFOLIO_ID,
    PRIMARY_PORTFOLIO_NAME, PROFILE_MAX_FUTURE_STATE_YEAR, PROFILE_MAX_PLAN_END_AGE,
    PROFILE_MIN_FUTURE_STATE_YEAR, PROFILE_MIN_PLAN_END_AGE, RECONCILE_STATUS_ACTIVE,
    RECONCILE_STATUS_SUPERSEDED, SECURITY_TX_TYPES, SPENDING_CATEGORY_FLOW_GROUPS,
    TAX_GROUP_CHARITABLE, TAX_GROUP_CHILDCARE_2441, TAX_GROUP_EDUCATION_8863_529,
    TAX_GROUP_FEDERAL_INCOME_TAX, TAX_GROUP_MEDICAL, TAX_GROUP_MORTGAGE_INTEREST,
    TAX_GROUP_NONE, TAX_GROUP_PROPERTY_TAX, TAX_GROUP_SCHED_C_BUSINESS, TAX_GROUP_SCHED_E_RENTAL,
    TAX_GROUP_STATE_LOCAL_TAX, VALID_ITEMIZED_DEDUCTION_MODES, get_default_data_dir,
    get_default_db_path, parse_semver,
)
from ebenezer.finance.date_utils import user_today, validate_user_timezone
from ebenezer.finance.decumulation_models import detect_life_stage
from ebenezer.secrets_store import (
    ensure_parent_directory_for_private_file,
    harden_sqlite_file_permissions,
)
from ebenezer.text_keys import normalize_text_key
from ebenezer.tx_type_inference import infer_cash_tx_type

logger = logging.getLogger(__name__)

DB_WRITE_LOCK = threading.RLock()
_MCP_GUARD_LOCK = threading.RLock()
_MCP_READONLY_MODE: bool = False
_MCP_FIRST_BOOT_INIT_ACTIVE: bool = False
_MCP_CLONE_WRITE_PATHS: Set[Path] = set()
_MCP_DEMO_WRITE_PATHS: Set[Path] = set()

def enable_mcp_readonly_mode() -> None:
    """Enables process-wide MCP read-only SQLite enforcement."""
    global _MCP_READONLY_MODE
    with _MCP_GUARD_LOCK: _MCP_READONLY_MODE = True

def is_mcp_readonly_mode() -> bool:
    """Returns True when MCP read-only SQLite enforcement is active."""
    with _MCP_GUARD_LOCK: return _MCP_READONLY_MODE

@contextmanager
def mcp_readonly_scope(enabled: bool = True) -> Generator[None, None, None]:
    """Context manager setting `_MCP_READONLY_MODE` and restoring the prior flag on exit."""
    global _MCP_READONLY_MODE
    with _MCP_GUARD_LOCK: prev, _MCP_READONLY_MODE = _MCP_READONLY_MODE, bool(enabled)
    try: yield
    finally:
        with _MCP_GUARD_LOCK: _MCP_READONLY_MODE = prev

@contextmanager
def mcp_first_boot_scope() -> Generator[None, None, None]:
    """Allows empty-dir first-boot initialization strictly inside `<data_dir>/files`."""
    global _MCP_FIRST_BOOT_INIT_ACTIVE
    with _MCP_GUARD_LOCK: prev, _MCP_FIRST_BOOT_INIT_ACTIVE = _MCP_FIRST_BOOT_INIT_ACTIVE, True
    try: yield
    finally:
        with _MCP_GUARD_LOCK: _MCP_FIRST_BOOT_INIT_ACTIVE = prev

@contextmanager
def mcp_clone_write_scope(target_db_path: Union[str, Path]) -> Generator[None, None, None]:
    """Temporarily permits write access strictly for a newly minted scenario clone DB path."""
    resolved = Path(target_db_path).resolve(strict=False)
    if resolved.is_file() and resolved.stat().st_size > 0:
        raise PermissionError(f"Refusing to register existing non-empty database '{resolved.name}' for MCP clone write.")
    with _MCP_GUARD_LOCK: _MCP_CLONE_WRITE_PATHS.add(resolved)
    try: yield
    finally:
        with _MCP_GUARD_LOCK: _MCP_CLONE_WRITE_PATHS.discard(resolved)

@contextmanager
def mcp_demo_write_scope(target_db_path: Union[str, Path]) -> Generator[None, None, None]:
    """Temporarily permits write access strictly for an isolated bundled `demo_*.db` datafile."""
    raw_p = Path(target_db_path)
    resolved = raw_p.resolve(strict=False)
    files_dir = (get_default_data_dir() / "files").resolve(strict=False)
    is_demo = resolved.stem == "demo_household" or resolved.stem.startswith("demo_")
    if raw_p.is_symlink() or resolved.suffix != ".db" or resolved.parent != files_dir or not is_demo:
        raise PermissionError(f"Refusing to register non-demo database '{resolved.name}' for MCP demo write.")
    with _MCP_GUARD_LOCK: _MCP_DEMO_WRITE_PATHS.add(resolved)
    try: yield
    finally:
        with _MCP_GUARD_LOCK: _MCP_DEMO_WRITE_PATHS.discard(resolved)


def is_mcp_writable_db_file(db_path: Optional[Union[str, Path]]) -> bool:
    """Returns True iff `db_path` is a non-symlink `<data_dir>/files/*.db` with `created_via_mcp == 1`."""
    if db_path is None:
        return False
    raw_str = str(db_path).strip()
    if not raw_str or raw_str == ":memory:" or raw_str.startswith("file:"):
        return False
    try:
        raw_p = Path(raw_str)
        if raw_p.is_symlink():
            return False
        resolved = raw_p.resolve(strict=False)
        files_dir = (get_default_data_dir() / "files").resolve(strict=False)
        if resolved.suffix != ".db" or resolved.parent != files_dir or not raw_p.is_file() or raw_p.stat().st_size == 0:
            return False
        with closing(sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True, timeout=5.0)) as conn:
            conn.execute("PRAGMA query_only=ON;")
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(system_state)").fetchall()}
            if "created_via_mcp" not in cols:
                return False
            row = conn.execute("SELECT created_via_mcp FROM system_state WHERE id = 1").fetchone()
            return bool(row is not None and int(row[0] or 0) == 1)
    except (sqlite3.Error, OSError, ValueError):
        return False


def normalize_category_key(raw_key: str) -> str:
    """Normalizes a category string (folding Latin accents and punctuation) into a snake_case key."""
    raw_str = str(raw_key or "").strip().lower()
    folded = "".join(
        ch for ch in unicodedata.normalize("NFKD", raw_str) if not unicodedata.combining(ch)
    )
    if ":" in folded:
        segs = [re.sub(r"[^a-z0-9]+", "_", p).strip("_") for p in folded.split(":")]
        segs = [s for s in segs if s]
        slug = ":".join(segs)[:80].strip(":")
        if not slug:
            segs_u = [re.sub(r"[^\w]+", "_", p, flags=re.UNICODE).strip("_") for p in raw_str.split(":")]
            slug = ":".join([s for s in segs_u if s])[:80].strip(":")
    else:
        slug = re.sub(r"[^a-z0-9]+", "_", folded).strip("_")[:64]
        if not slug:
            slug = re.sub(r"[^\w]+", "_", raw_str, flags=re.UNICODE).strip("_")[:64]
    if not slug: raise ValueError("Category key cannot be empty.")
    return slug

def sql_normalize_category_key(val: Any) -> str:
    """Deterministic SQLite `EB_NORM_CAT` scalar wrapper returning `''` on blank inputs."""
    s = str(val or "").strip()
    if not s: return ""
    try: return normalize_category_key(s)
    except ValueError: return s.lower()


class ConflictError(Exception):
    """Raised when an optimistic concurrency check (`expected_version`) fails due to a concurrent update."""


class DatabaseVersionError(RuntimeError):
    """Raised when an on-disk SQLite database predates `0.10.0` or is newer than the running software."""


REPORT_ID_RE = re.compile(r"\A[a-z][a-z0-9_]{1,63}\Z", re.ASCII)
VALID_REPORT_DISPLAY_MODES: Tuple[str, ...] = ("table", "chart", "both")
VALID_REPORT_CHART_TYPES: Tuple[str, ...] = ("bar", "grouped_bar", "stacked_bar", "line", "pie")


def validate_report_id(raw_id: Any) -> str:
    """Validates a canonical `report_id` (`^[a-z][a-z0-9_]{1,63}$`)."""
    if isinstance(raw_id, bool) or not isinstance(raw_id, str):
        raise ValueError("report_id must be a non-empty string.")
    if not REPORT_ID_RE.fullmatch(raw_id):
        raise ValueError(
            f"Invalid report_id {raw_id!r}. Expected 2-64 lowercase alphanumeric/underscore characters starting with a-z."
        )
    return raw_id


def validate_report_display_mode(raw_mode: Any) -> str:
    """Validates `default_display_mode` against `('table', 'chart', 'both')`."""
    if isinstance(raw_mode, bool) or not isinstance(raw_mode, str):
        raise ValueError(
            f"Invalid default_display_mode {raw_mode!r}. Expected one of {VALID_REPORT_DISPLAY_MODES}."
        )
    clean = raw_mode.strip().lower()
    if clean not in VALID_REPORT_DISPLAY_MODES:
        raise ValueError(
            f"Invalid default_display_mode '{raw_mode}'. Expected one of {VALID_REPORT_DISPLAY_MODES}."
        )
    return clean


def validate_report_chart_type(raw_chart_type: Any) -> str:
    """Validates `default_chart_type` against `('bar', 'grouped_bar', 'stacked_bar', 'line', 'pie')`."""
    if isinstance(raw_chart_type, bool) or not isinstance(raw_chart_type, str):
        raise ValueError(
            f"Invalid default_chart_type {raw_chart_type!r}. Expected one of {VALID_REPORT_CHART_TYPES}."
        )
    clean = raw_chart_type.strip().lower()
    if clean not in VALID_REPORT_CHART_TYPES:
        raise ValueError(
            f"Invalid default_chart_type '{raw_chart_type}'. Expected one of {VALID_REPORT_CHART_TYPES}."
        )
    return clean


SS_CLAIMING_SWEEPS_DDL: str = """
CREATE TABLE IF NOT EXISTS ss_claiming_sweeps (
    optimization_goal TEXT NOT NULL CHECK (optimization_goal IN ('heirs', 'self', 'roth_bequest')),
    status TEXT NOT NULL CHECK (status IN ('complete', 'partial')),
    anchor_c1 INTEGER NOT NULL CHECK (anchor_c1 BETWEEN 62 AND 70),
    anchor_c2 INTEGER DEFAULT NULL CHECK (anchor_c2 IS NULL OR (anchor_c2 BETWEEN 62 AND 70)),
    has_partner INTEGER NOT NULL DEFAULT 1 CHECK (has_partner IN (0, 1)),
    include_corner_scouts INTEGER NOT NULL DEFAULT 1 CHECK (include_corner_scouts IN (0, 1)),
    dp_precision TEXT NOT NULL DEFAULT 'standard' CHECK (dp_precision IN ('standard', 'high')),
    eligible_count INTEGER NOT NULL CHECK (eligible_count BETWEEN 1 AND 81),
    completed_count INTEGER NOT NULL CHECK (completed_count BETWEEN 0 AND 81),
    as_of_local_date TEXT NOT NULL,
    computed_at TEXT NOT NULL,
    source_state_revision INTEGER NOT NULL,
    inputs_snapshot_json TEXT NOT NULL,
    cells_json TEXT NOT NULL,
    PRIMARY KEY (optimization_goal, status)
)
""".strip()


def _system_state_table_ddl() -> str:
    return (
        "CREATE TABLE IF NOT EXISTS system_state ("
        "id INTEGER PRIMARY KEY CHECK (id = 1), state_revision INTEGER NOT NULL DEFAULT 1, "
        "last_mutation_type TEXT NOT NULL DEFAULT 'init', last_mutation_at TEXT NOT NULL, "
        "last_market_poll_at TEXT NOT NULL, last_projection_poll_at TEXT NOT NULL, "
        f"app_version TEXT NOT NULL DEFAULT '{APP_VERSION}', migrated_at TEXT NOT NULL DEFAULT '', "
        "created_via_mcp INTEGER NOT NULL DEFAULT 0 CHECK (created_via_mcp IN (0, 1)))"
    )


def migrate_to_0_13_0(conn: sqlite3.Connection) -> None:
    """v0.13.0 forward migration creating the `ss_claiming_sweeps` persistence table."""
    conn.execute(SS_CLAIMING_SWEEPS_DDL)


def migrate_to_0_14_0(conn: sqlite3.Connection) -> None:
    """v0.14.0 forward migration adding `system_state.created_via_mcp` provenance guard."""
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(system_state)").fetchall()}
    if "created_via_mcp" in cols:
        return
    row = conn.execute(
        "SELECT id, state_revision, last_mutation_type, last_mutation_at, "
        "last_market_poll_at, last_projection_poll_at, app_version, migrated_at "
        "FROM system_state WHERE id = 1"
    ).fetchone()
    conn.execute("DROP TABLE system_state")
    conn.execute(_system_state_table_ddl())
    if row is not None:
        conn.execute(
            "INSERT INTO system_state (id, state_revision, last_mutation_type, last_mutation_at, "
            "last_market_poll_at, last_projection_poll_at, app_version, migrated_at, created_via_mcp) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)",
            tuple(row),
        )


DB_SCHEMA_MIGRATIONS: Tuple[Tuple[str, Callable[[sqlite3.Connection], None]], ...] = (
    ("0.13.0", migrate_to_0_13_0),
    ("0.14.0", migrate_to_0_14_0),
)

CASHFLOW_ENTRIES_VIEW_DDL: str = """
CREATE VIEW IF NOT EXISTS v_cashflow_entries AS
SELECT
    t.id AS tx_id, SUBSTR(t.posted_date, 1, 10) AS posted_date, t.account_id AS account_id,
    a.name AS account_name, a.account_type AS account_type, a.owner AS account_owner,
    COALESCE(a.is_closed, 0) AS is_closed, COALESCE(a.is_inherited, 0) AS is_inherited,
    COALESCE(a.is_deductible_mortgage, 0) AS is_deductible_mortgage, t.tx_type AS tx_type,
    t.payee AS payee, t.amount AS leg_amount, t.category AS leg_category, t.memo AS leg_memo,
    COALESCE(t.shares_delta, 0.0) AS shares_delta, COALESCE(t.price_per_share, 0.0) AS price_per_share,
    COALESCE(t.cost_basis_delta, 0.0) AS cost_basis_delta,
    CASE WHEN EXISTS (SELECT 1 FROM capex_items ci WHERE ci.linked_transaction_id = t.id AND COALESCE(ci.is_retired, 0) = 0) THEN 1 ELSE 0 END AS is_linked_capex,
    COALESCE(a.is_employer_plan, 0) AS is_employer_plan, COALESCE(t.fee, 0.0) AS fee,
    COALESCE(t.ticker, '') AS ticker, 0 AS has_sibling_loan_transfer,
    0 AS has_sibling_deductible_mortgage_transfer
FROM transactions t JOIN accounts a ON a.id = t.account_id
WHERE COALESCE(t.reconcile_status, 'active') != 'superseded' AND COALESCE(t.is_split, 0) = 0
  AND UPPER(TRIM(COALESCE(t.tx_type, ''))) != 'TRANSFER' AND t.transfer_account_id IS NULL
  AND t.transfer_tx_id IS NULL AND UPPER(TRIM(COALESCE(t.category, ''))) != 'TRANSFER'
UNION ALL
SELECT
    t.id AS tx_id, SUBSTR(t.posted_date, 1, 10) AS posted_date, t.account_id AS account_id,
    a.name AS account_name, a.account_type AS account_type, a.owner AS account_owner,
    COALESCE(a.is_closed, 0) AS is_closed, COALESCE(a.is_inherited, 0) AS is_inherited,
    COALESCE(a.is_deductible_mortgage, 0) AS is_deductible_mortgage, t.tx_type AS tx_type,
    t.payee AS payee, ts.amount AS leg_amount, ts.category AS leg_category, ts.memo AS leg_memo,
    0.0 AS shares_delta, 0.0 AS price_per_share, 0.0 AS cost_basis_delta,
    CASE WHEN EXISTS (SELECT 1 FROM capex_items ci WHERE ci.linked_transaction_id = t.id AND COALESCE(ci.is_retired, 0) = 0) THEN 1 ELSE 0 END AS is_linked_capex,
    COALESCE(a.is_employer_plan, 0) AS is_employer_plan, 0.0 AS fee, '' AS ticker,
    CASE WHEN EXISTS (SELECT 1 FROM transaction_splits ts_l JOIN accounts a_l ON a_l.id = ts_l.transfer_account_id WHERE ts_l.transaction_id = t.id AND ts_l.amount < 0 AND UPPER(TRIM(COALESCE(a_l.account_type, ''))) = 'LOAN') THEN 1 ELSE 0 END AS has_sibling_loan_transfer,
    CASE WHEN EXISTS (SELECT 1 FROM transaction_splits ts_m JOIN accounts a_m ON a_m.id = ts_m.transfer_account_id WHERE ts_m.transaction_id = t.id AND ts_m.amount < 0 AND UPPER(TRIM(COALESCE(a_m.account_type, ''))) = 'LOAN' AND COALESCE(a_m.is_deductible_mortgage, 0) = 1) THEN 1 ELSE 0 END AS has_sibling_deductible_mortgage_transfer
FROM transactions t JOIN transaction_splits ts ON ts.transaction_id = t.id JOIN accounts a ON a.id = t.account_id
WHERE COALESCE(t.reconcile_status, 'active') != 'superseded' AND COALESCE(t.is_split, 0) = 1
  AND UPPER(TRIM(COALESCE(t.tx_type, ''))) != 'TRANSFER' AND t.transfer_account_id IS NULL
  AND t.transfer_tx_id IS NULL AND ts.transfer_account_id IS NULL AND ts.transfer_tx_id IS NULL
  AND UPPER(TRIM(COALESCE(ts.category, ''))) != 'TRANSFER'
""".strip()


def utc_now_iso() -> str:
    """Returns current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_transaction_fingerprint(
    account_id: int,
    posted_date: str,
    amount: float,
    payee: str,
    external_id: Optional[str] = None,
    tx_type: str = "",
    ticker: str = "",
    shares_delta: float = 0.0,
) -> str:
    """Computes a deterministic SHA-256 fingerprint for register entry deduplication."""
    norm_date = posted_date.strip()[:10]
    amount_cents = int(round(float(amount) * 100))
    norm_payee = " ".join(payee.strip().lower().split())
    ext = (external_id or "").strip().lower()
    norm_sym = (ticker or "").strip().upper()
    shares_micros = int(round(float(shares_delta) * 1_000_000))
    if norm_sym or shares_micros != 0:
        norm_type = (tx_type or "").strip().lower()
        raw = f"{account_id}|{norm_date}|{norm_type}|{amount_cents}|{norm_sym}|{shares_micros}|{norm_payee}|{ext}"
    else:
        raw = f"{account_id}|{norm_date}|{amount_cents}|{norm_payee}|{ext}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_raw_statement_fingerprint(
    account_id: int = 0,
    posted_date: str = "",
    tx_type: str = "",
    amount: float = 0.0,
    payee: str = "",
    external_id: Optional[str] = None,
    ticker: str = "",
    shares_delta: float = 0.0,
    *,
    use_account_id: bool = False,
    preserve_raw_tx_type: bool = False,
) -> str:
    """
    Computes an account-independent (`eff_aid = 0` by default, `MF-37`) and direction-canonical
    (`cash_in`/`cash_out` on unlinked cash rows, `MF-10`) SHA-256 provenance fingerprint from
    unmodified statement inputs.
    """
    norm_date = posted_date.strip()[:10]
    amount_cents = int(round(float(amount) * 100))
    norm_payee = " ".join((payee or "").strip().lower().split())
    ext = (external_id or "").strip().lower()
    norm_sym = (ticker or "").strip().upper()
    shares_micros = int(round(float(shares_delta) * 1_000_000))
    raw_type = (tx_type or "").strip().lower()
    if (
        not preserve_raw_tx_type
        and not norm_sym
        and shares_micros == 0
        and raw_type in ("cash_in", "cash_out", "transfer")
    ):
        norm_type = infer_cash_tx_type(amount_cents)
    else:
        norm_type = raw_type
    eff_aid = int(account_id) if use_account_id else 0
    raw = f"stmt_v1|{eff_aid}|{norm_date}|{norm_type}|{amount_cents}|{norm_sym}|{shares_micros}|{norm_payee}|{ext}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_legacy_raw_statement_fingerprints(
    *, account_id: int, posted_date: str = "", tx_type: str = "", amount: float = 0.0,
    payee: str = "", external_id: Optional[str] = None, ticker: str = "", shares_delta: float = 0.0,
) -> Tuple[str, str]:
    """Returns `(canonical_type_fp, preserved_raw_type_fp)` legacy `account_id`-scoped statement fingerprints."""
    kw = dict(
        account_id=int(account_id), posted_date=posted_date, tx_type=tx_type, amount=amount,
        payee=payee, external_id=external_id, ticker=ticker, shares_delta=shares_delta, use_account_id=True,
    )
    return (
        compute_raw_statement_fingerprint(**kw, preserve_raw_tx_type=False),
        compute_raw_statement_fingerprint(**kw, preserve_raw_tx_type=True),
    )


def find_existing_statement_tx_in_conn(
    conn: sqlite3.Connection, *, account_id: int, raw_stmt_fp: str, occ: int,
    real_ext_id: Optional[str], is_security: bool, tx_type: str, ticker: str,
    shares_delta: float, incoming_amt: float, norm_date: str,
    alt_raw_stmt_fps: Optional[Sequence[str]] = None,
) -> Optional[sqlite3.Row]:
    """Locates an active register row matching an incoming statement entry across user edits or `merge` remapping."""
    cand_raw_fps = [fp_v for fp_v in dict.fromkeys([raw_stmt_fp, *(alt_raw_stmt_fps or ())]) if fp_v]
    if cand_raw_fps:
        ph_raw = ",".join("?" for _ in cand_raw_fps)
        by_raw = conn.execute(
            f"SELECT * FROM transactions WHERE account_id = ? AND raw_statement_fingerprint IN ({ph_raw}) "
            "AND COALESCE(reconcile_status, 'active') != 'superseded' ORDER BY id ASC LIMIT 1",
            [int(account_id), *cand_raw_fps],
        ).fetchone()
        if by_raw is not None:
            return by_raw
    if occ != 0 or not real_ext_id:
        return None
    if is_security:
        return conn.execute(
            "SELECT * FROM transactions WHERE account_id = ? AND tx_type = ? "
            "AND UPPER(TRIM(COALESCE(ticker, ''))) = ? AND ABS(shares_delta - ?) < 1e-6 "
            "AND ABS(COALESCE(raw_statement_amount, amount) - ?) < 0.005 "
            "AND COALESCE(reconcile_status, 'active') != 'superseded' "
            "AND EB_LOWER(TRIM(COALESCE(external_id, ''))) = EB_LOWER(?) "
            "ORDER BY CASE WHEN posted_date = ? THEN 0 ELSE 1 END, id ASC LIMIT 1",
            (int(account_id), tx_type, ticker, float(shares_delta), float(incoming_amt), real_ext_id, norm_date),
        ).fetchone()
    return conn.execute(
        "SELECT * FROM transactions WHERE account_id = ? AND COALESCE(ticker, '') = '' "
        "AND ABS(COALESCE(raw_statement_amount, amount) - ?) < 0.005 "
        "AND COALESCE(reconcile_status, 'active') != 'superseded' "
        "AND EB_LOWER(TRIM(COALESCE(external_id, ''))) = EB_LOWER(?) "
        "ORDER BY CASE WHEN posted_date = ? THEN 0 ELSE 1 END, id ASC LIMIT 1",
        (int(account_id), float(incoming_amt), real_ext_id, norm_date),
    ).fetchone()


def _extract_sqlite_uri_file_path(raw_uri: str) -> Optional[Path]:
    parsed = urlparse(raw_uri)
    if "memory" in [v.lower() for v in parse_qs(parsed.query).get("mode", [])]:
        return None
    raw_p = url2pathname(parsed.path or "")
    return Path(raw_p) if raw_p and raw_p not in (":memory:", "/:memory:") else None


@contextmanager
def get_db_connection(db_path: Optional[Union[str, Path]] = None, write: bool = False) -> Generator[sqlite3.Connection, None, None]:
    """Opens a SQLite connection configured for multi-user concurrency (`busy_timeout=10000`, WAL, `foreign_keys=ON`)."""
    raw_db_str = str(db_path) if db_path is not None else str(get_default_db_path())
    is_uri = raw_db_str.startswith("file:")
    is_file_db = raw_db_str != ":memory:" and not is_uri
    resolved_path = Path(raw_db_str) if is_file_db else None
    eff_file_path = resolved_path if is_file_db else (_extract_sqlite_uri_file_path(raw_db_str) if is_uri else None)
    ro_enforce = False
    if is_mcp_readonly_mode():
        target_res = eff_file_path.resolve(strict=False) if eff_file_path is not None else None
        with _MCP_GUARD_LOCK:
            in_clone = target_res is not None and not is_uri and target_res in _MCP_CLONE_WRITE_PATHS
            in_demo = target_res is not None and not is_uri and target_res in _MCP_DEMO_WRITE_PATHS
            first_boot = _MCP_FIRST_BOOT_INIT_ACTIVE
        in_scoped_write = in_clone or in_demo or (eff_file_path is not None and not is_uri and is_mcp_writable_db_file(eff_file_path))
        if write:
            files_dir = (get_default_data_dir() / "files").resolve(strict=False)
            allow_first_boot = first_boot and not is_uri and target_res is not None and target_res.parent == files_dir and (not files_dir.exists() or not any(p.is_file() and p.stat().st_size > 0 for p in files_dir.glob("*.db")))
            if not in_scoped_write and not allow_first_boot:
                lbl = eff_file_path.name if eff_file_path is not None else raw_db_str
                raise PermissionError(f"MCP server is strictly read-only; write access to '{lbl}' is blocked.")
        else:
            if eff_file_path is not None and not in_scoped_write and not eff_file_path.is_file():
                raise FileNotFoundError(f"SQLite database '{eff_file_path.name}' does not exist.")
            ro_enforce = not in_scoped_write
    if is_file_db and resolved_path is not None and not ro_enforce:
        ensure_parent_directory_for_private_file(resolved_path)
    if write:
        DB_WRITE_LOCK.acquire()
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(raw_db_str, timeout=15.0, check_same_thread=False, uri=is_uri)
        if is_file_db and resolved_path is not None and not ro_enforce:
            harden_sqlite_file_permissions(resolved_path)
        conn.row_factory = sqlite3.Row
        if ro_enforce:
            conn.execute("PRAGMA query_only=ON;")
        conn.execute("PRAGMA busy_timeout=10000;")
        if not ro_enforce:
            conn.execute("PRAGMA journal_mode=WAL;")
            if is_file_db and resolved_path is not None:
                harden_sqlite_file_permissions(resolved_path)
            conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.create_function("EB_LOWER", 1, normalize_text_key, deterministic=True)
        conn.create_function("EB_NORM_CAT", 1, sql_normalize_category_key, deterministic=True)
        yield conn
        if write:
            conn.commit()
    except Exception:
        if write and conn is not None:
            conn.rollback()
        raise
    finally:
        if conn is not None:
            conn.close()
        if write:
            DB_WRITE_LOCK.release()


def checkpoint_database_wal(
    db_path: Optional[Union[str, Path]] = None,
) -> Optional[Tuple[int, int, int]]:
    """
    Flushes committed WAL frames into the primary SQLite database file and truncates the `-wal`
    file to `0` bytes (`PRAGMA wal_checkpoint(TRUNCATE);`) while holding `DB_WRITE_LOCK`.
    Returns `(busy, log_frames, checkpointed_frames)`, or `None` when `db_path` is in-memory,
    missing, empty, or a symbolic link.
    """
    resolved_path = Path(db_path) if db_path is not None else get_default_db_path()
    raw_path = str(resolved_path)
    if not raw_path or raw_path == ":memory:" or raw_path.startswith("file:"):
        return None
    if resolved_path.is_symlink() or not resolved_path.is_file():
        return None
    try:
        if resolved_path.stat().st_size == 0:
            return None
    except OSError:
        return None

    with DB_WRITE_LOCK:
        if resolved_path.is_symlink() or not resolved_path.is_file():
            return None
        if resolved_path.stat().st_size == 0:
            return None
        try:
            ro_uri = f"{resolved_path.resolve().as_uri()}?mode=ro"
            with closing(sqlite3.connect(ro_uri, uri=True, timeout=15.0)) as ro_conn:
                ro_conn.row_factory = sqlite3.Row
                ro_conn.execute("PRAGMA busy_timeout=10000;")
                tbl = ro_conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='system_state'"
                ).fetchone()
                if tbl is None:
                    return None
                sys_cols = {
                    str(r["name"])
                    for r in ro_conn.execute("PRAGMA table_info(system_state)").fetchall()
                }
                if "app_version" not in sys_cols:
                    return None
                sys_row = ro_conn.execute(
                    "SELECT app_version FROM system_state WHERE id = 1"
                ).fetchone()
                if sys_row is None:
                    return None
                ver_action, _, _ = _evaluate_db_version_action(
                    sys_row["app_version"], APP_VERSION, resolved_path.name
                )
                if ver_action not in ("noop", "patch_rollback"):
                    return None
        except (DatabaseVersionError, sqlite3.Error, OSError):
            return None

        with get_db_connection(db_path=resolved_path, write=True) as conn:
            row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
        harden_sqlite_file_permissions(resolved_path)
        return (0, 0, 0) if row is None else (int(row[0]), int(row[1]), int(row[2]))


def _bump_state_revision(conn: sqlite3.Connection, mutation_type: str) -> int:
    """Atomically increments the monotonic `state_revision` counter inside an active write transaction."""
    now = utc_now_iso()
    conn.execute(
        """
        UPDATE system_state
        SET state_revision = state_revision + 1,
            last_mutation_type = ?,
            last_mutation_at = ?
        WHERE id = 1
        """,
        (mutation_type, now),
    )
    row = conn.execute("SELECT state_revision FROM system_state WHERE id = 1").fetchone()
    return int(row["state_revision"]) if row else 1

CATEGORY_RULES_TABLE_DDL: str = """
CREATE TABLE IF NOT EXISTS category_rules (
    category_key TEXT PRIMARY KEY,
    display_name TEXT NOT NULL DEFAULT '',
    flow_group TEXT NOT NULL DEFAULT 'essential' CHECK (flow_group IN (
        'essential', 'discretionary', 'non_recurring',
        'earned_income', 'social_security', 'pension_annuity', 'yield_income', 'other_inflow',
        'retirement_contribution', 'retirement_distribution', 'ledger_system'
    )),
    tax_group TEXT NOT NULL DEFAULT 'none' CHECK (tax_group IN (
        'none', 'charitable', 'medical', 'property_tax', 'state_local_tax',
        'mortgage_interest', 'federal_income_tax', 'form_8606_nondeductible_ira',
        'sched_c_business', 'sched_e_rental', 'childcare_2441',
        'education_8863_529', 'adjustments_and_credits'
    )),
    annual_max_dollars REAL DEFAULT NULL,
    is_system INTEGER NOT NULL DEFAULT 0 CHECK (is_system IN (0, 1)),
    version INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
)
""".strip()

_CANONICAL_SYSTEM_SEED_COUNT: int = sum(1 for _r in CANONICAL_SEED_CATEGORIES if _r[4])


def infer_default_tax_group_for_category(cat_key: str, display_name: str = "") -> str:
    """Infers default `tax_group` for newly discovered or upgraded custom categories."""
    seed = CANONICAL_SEED_CATEGORY_MAP.get(cat_key)
    if seed is not None:
        return seed[2]
    probe = f"{cat_key} {display_name}".lower().replace(":", " ").replace("_", " ")
    if re.search(r"\bcharit|\bdonat|\bphilanth|\btithe|\bnonprofit\b", probe):
        return TAX_GROUP_CHARITABLE
    if re.search(r"\bmedic|\bhealth|\bdoctor|\bdent|\bvision|\bpharm|\bhospital\b", probe):
        return TAX_GROUP_MEDICAL
    if re.search(
        r"\b(?:property|real\s+estate)\b.*\btax|\btax\w*\s+(?:property|real\s+estate)\b",
        probe,
    ):
        return TAX_GROUP_PROPERTY_TAX
    if re.search(r"\bmortgage\s+interest\b", probe):
        return TAX_GROUP_MORTGAGE_INTEREST
    if re.search(
        r"\bfederal\b.*\btax|\btax\w*\s+federal\b|\birs\b|\b1040\b|\bself\s+employment\s+tax|\bse\s+tax\b",
        probe,
    ):
        return TAX_GROUP_FEDERAL_INCOME_TAX
    if re.search(
        r"\b(?:state|local|sales|city|county|municipal)\b.*\btax|\btax\w*\s+(?:state|local|sales|city|county|municipal)\b|\bsalt\b",
        probe,
    ) or cat_key.startswith(("taxes:", "tax:")):
        return TAX_GROUP_STATE_LOCAL_TAX
    if re.search(r"\bchild\s*care|\bday\s*care|\bdependent\s+care\b", probe):
        return TAX_GROUP_CHILDCARE_2441
    if re.search(r"\btuition|\b529\b|\bcollege\b", probe):
        return TAX_GROUP_EDUCATION_8863_529
    if re.search(r"\brental\b|\broyalt", probe):
        return TAX_GROUP_SCHED_E_RENTAL
    if re.search(r"\bconsulting\b|\bself\s*employ|\bbusiness\b|\bfreelance\b", probe):
        return TAX_GROUP_SCHED_C_BUSINESS
    return TAX_GROUP_NONE


def seed_canonical_categories_in_conn(conn: sqlite3.Connection, *, system_only: bool = False) -> None:
    """Idempotently inserts missing `CANONICAL_SEED_CATEGORIES` rows into `category_rules`."""
    now = utc_now_iso()
    rows_to_seed = [
        (ck, disp, fg, tg, 1 if is_sys else 0, now)
        for ck, disp, fg, tg, is_sys in CANONICAL_SEED_CATEGORIES
        if (not system_only or is_sys)
    ]
    conn.executemany(
        """
        INSERT OR IGNORE INTO category_rules (
            category_key, display_name, flow_group, tax_group, annual_max_dollars, is_system, version, updated_at
        ) VALUES (?, ?, ?, ?, NULL, ?, 1, ?)
        """,
        rows_to_seed,
    )


def _needs_category_rules_upgrade_or_seed(conn: sqlite3.Connection) -> Tuple[bool, bool]:
    """Returns `(needs_legacy_rebuild, needs_system_seed)` for an existing SQLite database."""
    cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(category_rules)").fetchall()}
    if not cols or "flow_group" not in cols or "tax_group" not in cols or "is_system" not in cols:
        return True, True
    sys_cnt = int(conn.execute("SELECT COUNT(*) FROM category_rules WHERE is_system = 1").fetchone()[0])
    alias_keys = tuple(LEGACY_IMPORT_CATEGORY_ALIASES.keys())
    ph = ",".join("?" for _ in alias_keys)
    has_legacy_syns = (
        conn.execute(
            f"""
            SELECT 1 FROM transactions WHERE EB_LOWER(TRIM(COALESCE(category, ''))) IN ({ph})
            UNION ALL
            SELECT 1 FROM transaction_splits WHERE EB_LOWER(TRIM(COALESCE(category, ''))) IN ({ph})
            UNION ALL
            SELECT 1 FROM payee_rules WHERE EB_LOWER(TRIM(COALESCE(category, ''))) IN ({ph})
            UNION ALL
            SELECT 1 FROM category_rules WHERE EB_LOWER(TRIM(COALESCE(category_key, ''))) IN ({ph})
            LIMIT 1
            """,
            (*alias_keys, *alias_keys, *alias_keys, *alias_keys),
        ).fetchone()
        is not None
    )
    return has_legacy_syns, (sys_cnt < _CANONICAL_SYSTEM_SEED_COUNT)


def upgrade_legacy_category_rules_in_conn(conn: sqlite3.Connection) -> None:
    """Rebuilds pre-M2b `spend_tier` `category_rules` tables into the unified baseline DDL and deduplicates legacy synonym keys."""
    now = utc_now_iso()
    cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(category_rules)").fetchall()}
    merged_legacy: Dict[str, Tuple[str, str, str, Optional[float], int, int, str]] = {}
    if cols and "flow_group" not in cols:
        old_rows = conn.execute(
            "SELECT category_key, display_name, spend_tier, annual_max_dollars, version, updated_at FROM category_rules"
        ).fetchall()
        conn.execute("DROP TABLE IF EXISTS category_rules")
        conn.execute(CATEGORY_RULES_TABLE_DDL)
        for r in old_rows:
            raw_k = normalize_category_key(str(r["category_key"]))
            ck = LEGACY_IMPORT_CATEGORY_ALIASES.get(raw_k, raw_k)
            seed = CANONICAL_SEED_CATEGORY_MAP.get(ck)
            raw_disp = str(r["display_name"] or "").strip()
            raw_tier = str(r["spend_tier"] or "essential").strip().lower()
            raw_cap = float(r["annual_max_dollars"]) if r["annual_max_dollars"] is not None else None
            ver = max(1, int(r["version"] or 1))
            upd = str(r["updated_at"] or now)
            if seed is not None and (seed[3] or seed[1] not in SPENDING_CATEGORY_FLOW_GROUPS):
                disp, fg, tg, is_sys_b = seed
                cap_v: Optional[float] = None
                is_sys = 1 if is_sys_b else 0
            else:
                fg = LEGACY_SPEND_TIER_TO_FLOW_GROUP.get(raw_tier, FLOW_GROUP_ESSENTIAL)
                disp = raw_disp or (seed[0] if seed is not None else "")
                tg = seed[2] if seed is not None else infer_default_tax_group_for_category(ck, disp)
                cap_v = raw_cap if fg in SPENDING_CATEGORY_FLOW_GROUPS else None
                is_sys = 0
            prev = merged_legacy.get(ck)
            if prev is None or (prev[3] is None and cap_v is not None):
                merged_legacy[ck] = (ck, disp, fg, cap_v, is_sys, ver, upd)
                if prev is not None and not disp and prev[1]:
                    merged_legacy[ck] = (ck, prev[1], fg, cap_v, is_sys, max(ver, prev[5]), upd)
            conn.execute(
                """
                INSERT OR REPLACE INTO category_rules (
                    category_key, display_name, flow_group, tax_group, annual_max_dollars, is_system, version, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    merged_legacy[ck][0],
                    merged_legacy[ck][1],
                    merged_legacy[ck][2],
                    seed[2] if (seed is not None and (seed[3] or seed[1] not in SPENDING_CATEGORY_FLOW_GROUPS)) else infer_default_tax_group_for_category(ck, merged_legacy[ck][1]),
                    merged_legacy[ck][3],
                    merged_legacy[ck][4],
                    merged_legacy[ck][5],
                    merged_legacy[ck][6],
                ),
            )
    elif not cols:
        conn.execute(CATEGORY_RULES_TABLE_DDL)

    for legacy_k, canon_k in LEGACY_IMPORT_CATEGORY_ALIASES.items():
        conn.execute(
            "UPDATE transactions SET category = ? WHERE EB_LOWER(TRIM(COALESCE(category, ''))) = ?",
            (canon_k, legacy_k),
        )
        conn.execute(
            "UPDATE transaction_splits SET category = ? WHERE EB_LOWER(TRIM(COALESCE(category, ''))) = ?",
            (canon_k, legacy_k),
        )
        conn.execute(
            "UPDATE payee_rules SET category = ? WHERE EB_LOWER(TRIM(COALESCE(category, ''))) = ?",
            (canon_k, legacy_k),
        )
        conn.execute(
            "DELETE FROM category_rules WHERE EB_LOWER(TRIM(COALESCE(category_key, ''))) = ?",
            (legacy_k,),
        )

    seed_canonical_categories_in_conn(conn, system_only=False)

    disc_rows = conn.execute(
        """
        SELECT DISTINCT TRIM(category) AS raw_cat FROM transactions WHERE TRIM(COALESCE(category, '')) != ''
        UNION
        SELECT DISTINCT TRIM(category) AS raw_cat FROM transaction_splits WHERE TRIM(COALESCE(category, '')) != ''
        UNION
        SELECT DISTINCT TRIM(category) AS raw_cat FROM payee_rules WHERE TRIM(COALESCE(category, '')) != ''
        """
    ).fetchall()
    existing_keys = {
        str(r["category_key"]) for r in conn.execute("SELECT category_key FROM category_rules").fetchall()
    }
    for dr in disc_rows:
        raw_c = str(dr["raw_cat"] or "").strip()
        if not raw_c:
            continue
        try:
            ck_d = normalize_category_key(raw_c)
        except ValueError:
            continue
        ck_d = LEGACY_IMPORT_CATEGORY_ALIASES.get(ck_d, ck_d)
        if ck_d in existing_keys:
            continue
        disp_d = raw_c if (raw_c != ck_d and (":" in raw_c or any(c.isupper() for c in raw_c))) else ""
        fg_d = FLOW_GROUP_DISCRETIONARY if re.search(r"dining|restaurant|coffee|cafe|travel|vacat|entertain|shop|gift|charit|subscrip|hobb", f"{ck_d} {disp_d}".lower()) else FLOW_GROUP_ESSENTIAL
        tg_d = infer_default_tax_group_for_category(ck_d, disp_d)
        conn.execute(
            """
            INSERT OR IGNORE INTO category_rules (
                category_key, display_name, flow_group, tax_group, annual_max_dollars, is_system, version, updated_at
            ) VALUES (?, ?, ?, ?, NULL, 0, 1, ?)
            """,
            (ck_d, disp_d, fg_d, tg_d, now),
        )
        existing_keys.add(ck_d)


def seed_primary_portfolio(conn: sqlite3.Connection) -> None:
    """Ensures the canonical Primary Portfolio (`id='primary'`) exists."""
    row = conn.execute(
        "SELECT id FROM portfolios WHERE id = ? OR is_primary = 1",
        (PRIMARY_PORTFOLIO_ID,),
    ).fetchone()
    if not row:
        now = utc_now_iso()
        conn.execute(
            """
            INSERT INTO portfolios (id, name, strategy_source, is_primary, sort_order, version, created_at, updated_at)
            VALUES (?, ?, '', 1, 0, 1, ?, ?)
            """,
            (PRIMARY_PORTFOLIO_ID, PRIMARY_PORTFOLIO_NAME, now, now),
        )


def create_pre_migration_backup(db_path: Path, stored_version: str) -> Path:
    """Creates an atomic pre-migration SQLite `.bak.<version>` snapshot before executing forward migrations."""
    bak_path = Path(f"{db_path}.bak.{stored_version}")
    ensure_parent_directory_for_private_file(bak_path)
    if bak_path.exists() or bak_path.is_symlink():
        bak_path.unlink()
    with closing(sqlite3.connect(str(db_path), timeout=15.0)) as src_conn:
        src_conn.execute("PRAGMA busy_timeout=10000;")
        with closing(sqlite3.connect(str(bak_path), timeout=15.0)) as dst_conn:
            harden_sqlite_file_permissions(bak_path)
            dst_conn.execute("PRAGMA busy_timeout=10000;")
            src_conn.backup(dst_conn)
            harden_sqlite_file_permissions(bak_path)
    harden_sqlite_file_permissions(bak_path)
    return bak_path


def _evaluate_db_version_action(
    stored_version_raw: Any,
    app_version_str: str,
    db_label: str,
) -> Tuple[str, Tuple[int, int, int], str]:
    """
    Compares stored database `app_version` against running `app_version_str`.
    Returns `("noop" | "patch_rollback" | "upgrade", stored_sem, clean_stored_str)` or raises `DatabaseVersionError`.
    """
    clean_stored = str(stored_version_raw or "").strip()
    try:
        stored_sem = parse_semver(clean_stored)
    except InvalidInputError as exc:
        raise DatabaseVersionError(
            f"Database '{db_label}' carries invalid app_version {stored_version_raw!r}: {exc}"
        ) from exc
    app_sem = parse_semver(app_version_str)
    if stored_sem < (0, 10, 0):
        raise DatabaseVersionError(
            f"Database '{db_label}' uses an obsolete pre-0.10.0 schema (v{clean_stored}); "
            "recreate the data file or import from a ebenezer_backup_v1 JSON."
        )

    if stored_sem == app_sem:
        return "noop", stored_sem, clean_stored
    if (stored_sem[0], stored_sem[1]) > (app_sem[0], app_sem[1]):
        raise DatabaseVersionError(
            f"Database version {clean_stored} is newer than software version {app_version_str}; "
            "major/minor downgrades are not supported."
        )
    if (stored_sem[0], stored_sem[1]) == (app_sem[0], app_sem[1]) and stored_sem[2] > app_sem[2]:
        return "patch_rollback", stored_sem, clean_stored
    return "upgrade", stored_sem, clean_stored


def init_database(
    db_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    Initializes all `0.10.0+` SQLite tables and indexes, or runs registered `DB_SCHEMA_MIGRATIONS`
    when opening a prior `0.10.0+` database. Raises `DatabaseVersionError` on pre-`0.10.0` files or
    unsupported major/minor downgrades while permitting patch-only rollbacks (`0.10.2 -> 0.10.0`).
    """
    resolved_path = Path(db_path) if db_path is not None else get_default_db_path()
    app_sem = parse_semver(APP_VERSION)

    if resolved_path.exists() and resolved_path.stat().st_size > 0:
        has_system_state_row = False
        has_cashflow_view = False
        has_ss_sweeps_tbl = False
        has_created_via_mcp = False
        needs_cat_rebuild = False
        needs_sys_seed = False
        action = "noop"
        with get_db_connection(db_path=resolved_path, write=False) as rconn:
            has_cashflow_view = (
                rconn.execute("SELECT 1 FROM sqlite_master WHERE type='view' AND name='v_cashflow_entries'").fetchone()
                is not None
            )
            has_ss_sweeps_tbl = (
                rconn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ss_claiming_sweeps'").fetchone()
                is not None
            )
            needs_cat_rebuild, needs_sys_seed = _needs_category_rules_upgrade_or_seed(rconn)
            tbl = rconn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='system_state'"
            ).fetchone()
            if tbl is not None:
                sys_cols = {
                    str(r["name"]) for r in rconn.execute("PRAGMA table_info(system_state)").fetchall()
                }
                if "app_version" not in sys_cols:
                    raise DatabaseVersionError(
                        f"Database '{resolved_path.name}' uses an obsolete pre-0.10.0 schema without "
                        "system_state.app_version. Recreate the data file or import from a ebenezer_backup_v1 JSON."
                    )
                has_created_via_mcp = "created_via_mcp" in sys_cols
                sys_row = rconn.execute(
                    "SELECT id, app_version FROM system_state WHERE id = 1"
                ).fetchone()
                if sys_row is not None:
                    has_system_state_row = True
                    action, _, _ = _evaluate_db_version_action(
                        sys_row["app_version"], APP_VERSION, resolved_path.name
                    )

        if has_system_state_row:
            if action in ("noop", "patch_rollback") and not needs_cat_rebuild and not needs_sys_seed:
                if not has_cashflow_view or not has_ss_sweeps_tbl or not has_created_via_mcp:
                    with get_db_connection(db_path=resolved_path, write=True) as vconn:
                        if not has_created_via_mcp:
                            migrate_to_0_14_0(vconn)
                        if not has_ss_sweeps_tbl:
                            vconn.execute(SS_CLAIMING_SWEEPS_DDL)
                        if not has_cashflow_view:
                            vconn.execute(CASHFLOW_ENTRIES_VIEW_DDL)
                return
            with DB_WRITE_LOCK:
                with get_db_connection(db_path=resolved_path, write=False) as check_conn:
                    re_row = check_conn.execute("SELECT app_version FROM system_state WHERE id = 1").fetchone()
                    re_has_view = (
                        check_conn.execute("SELECT 1 FROM sqlite_master WHERE type='view' AND name='v_cashflow_entries'").fetchone()
                        is not None
                    )
                    re_has_sweeps = (
                        check_conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ss_claiming_sweeps'").fetchone()
                        is not None
                    )
                    re_has_created_via_mcp = "created_via_mcp" in {
                        str(r["name"]) for r in check_conn.execute("PRAGMA table_info(system_state)").fetchall()
                    }
                    re_cat_rebuild, re_sys_seed = _needs_category_rules_upgrade_or_seed(check_conn)
                    re_cat_cols = {
                        str(r["name"]) for r in check_conn.execute("PRAGMA table_info(category_rules)").fetchall()
                    }
                if re_row is None:
                    return
                re_action, stored_sem, clean_stored = _evaluate_db_version_action(
                    re_row["app_version"], APP_VERSION, resolved_path.name
                )
                if re_action in ("noop", "patch_rollback"):
                    if re_cat_rebuild:
                        if "flow_group" not in re_cat_cols and str(resolved_path) != ":memory:" and resolved_path.is_file():
                            create_pre_migration_backup(resolved_path, clean_stored)
                        with get_db_connection(db_path=resolved_path, write=True) as uconn:
                            if not re_has_created_via_mcp:
                                migrate_to_0_14_0(uconn)
                            upgrade_legacy_category_rules_in_conn(uconn)
                            if not re_has_sweeps:
                                uconn.execute(SS_CLAIMING_SWEEPS_DDL)
                            if not re_has_view:
                                uconn.execute(CASHFLOW_ENTRIES_VIEW_DDL)
                    elif re_sys_seed or not re_has_view or not re_has_sweeps or not re_has_created_via_mcp:
                        with get_db_connection(db_path=resolved_path, write=True) as vconn:
                            if not re_has_created_via_mcp:
                                migrate_to_0_14_0(vconn)
                            if re_sys_seed:
                                seed_canonical_categories_in_conn(vconn, system_only=True)
                            if not re_has_sweeps:
                                vconn.execute(SS_CLAIMING_SWEEPS_DDL)
                            if not re_has_view:
                                vconn.execute(CASHFLOW_ENTRIES_VIEW_DDL)
                    return
                pending_migs = sorted(
                    [
                        (parse_semver(ver), ver, mig_fn)
                        for ver, mig_fn in DB_SCHEMA_MIGRATIONS
                        if stored_sem < parse_semver(ver) <= app_sem
                    ],
                    key=lambda item: item[0],
                )
                if (pending_migs or "flow_group" not in re_cat_cols) and str(resolved_path) != ":memory:" and resolved_path.is_file():
                    create_pre_migration_backup(resolved_path, clean_stored)
                with get_db_connection(db_path=resolved_path, write=True) as wconn:
                    wconn.isolation_level = None
                    wconn.execute("BEGIN IMMEDIATE")
                    try:
                        for _target_sem, _target_ver, mig_fn in pending_migs:
                            mig_fn(wconn)
                        if re_cat_rebuild:
                            upgrade_legacy_category_rules_in_conn(wconn)
                        elif re_sys_seed:
                            seed_canonical_categories_in_conn(wconn, system_only=True)
                        wconn.execute(CASHFLOW_ENTRIES_VIEW_DDL)
                        now = utc_now_iso()
                        wconn.execute(
                            "UPDATE system_state SET app_version = ?, migrated_at = ? WHERE id = 1",
                            (APP_VERSION, now),
                        )
                        wconn.execute("COMMIT")
                    except Exception:
                        if wconn.in_transaction:
                            wconn.execute("ROLLBACK")
                        raise
                logger.info(
                    "Migrated database %s from v%s to v%s",
                    resolved_path,
                    clean_stored,
                    APP_VERSION,
                )
            return

    with get_db_connection(db_path=resolved_path, write=True) as conn:
        conn.executescript(
            f"""
            {_system_state_table_ddl()};
            CREATE TABLE IF NOT EXISTS user_profile (
                id INTEGER PRIMARY KEY CHECK (id = 1), person_1_name TEXT NOT NULL DEFAULT 'Person 1',
                retirement_age INTEGER NOT NULL DEFAULT {DEFAULT_RETIREMENT_AGE_USER},
                plan_end_age INTEGER NOT NULL DEFAULT {DEFAULT_PLAN_END_AGE},
                birth_year INTEGER NOT NULL DEFAULT 1978, is_retired INTEGER NOT NULL DEFAULT 0,
                stage_override INTEGER DEFAULT NULL, filing_status TEXT NOT NULL DEFAULT 'married_filing_jointly',
                household_size INTEGER NOT NULL DEFAULT 2, state TEXT NOT NULL DEFAULT '{DEFAULT_STATE_CODE}',
                state_tax_rate REAL NOT NULL DEFAULT {DEFAULT_STATE_TAX_RATE_PCT},
                local_tax_rate REAL NOT NULL DEFAULT {DEFAULT_LOCAL_TAX_RATE_PCT},
                future_state TEXT NOT NULL DEFAULT '{DEFAULT_FUTURE_STATE}', future_state_year INTEGER DEFAULT NULL,
                extend_salt_cap INTEGER NOT NULL DEFAULT {1 if DEFAULT_EXTEND_SALT_CAP else 0},
                asset_location_mode TEXT NOT NULL DEFAULT '{DEFAULT_ASSET_LOCATION_MODE}' CHECK (asset_location_mode IN ('tax_efficient', 'uniform')),
                itemized_deduction_mode TEXT NOT NULL DEFAULT '{DEFAULT_ITEMIZED_DEDUCTION_MODE}' CHECK (itemized_deduction_mode IN ('from_register', 'custom_override')),
                starting_property_tax_annual REAL NOT NULL DEFAULT 0.0, starting_mortgage_interest_annual REAL NOT NULL DEFAULT 0.0,
                starting_charitable_annual REAL NOT NULL DEFAULT 0.0, starting_medical_annual REAL NOT NULL DEFAULT 0.0,
                override_property_tax_annual REAL NOT NULL DEFAULT 0.0, override_mortgage_interest_annual REAL NOT NULL DEFAULT 0.0,
                override_charitable_annual REAL NOT NULL DEFAULT 0.0, override_medical_annual REAL NOT NULL DEFAULT 0.0,
                retirement_planning_mode TEXT NOT NULL DEFAULT '{DEFAULT_RETIREMENT_PLANNING_MODE}' CHECK (retirement_planning_mode IN ('fixed_both', 'solve_age', 'solve_spend')),
                retirement_spend_mode TEXT NOT NULL DEFAULT '{DEFAULT_RETIREMENT_SPEND_MODE}' CHECK (retirement_spend_mode IN ('match_current', 'planned_budget')),
                planned_retirement_spend REAL NOT NULL DEFAULT 0.0,
                bootstrap_threshold_months INTEGER NOT NULL DEFAULT {DEFAULT_BOOTSTRAP_THRESHOLD_MONTHS} CHECK (bootstrap_threshold_months IN (0, 3, 6, 12)),
                starting_net_pay_annual REAL NOT NULL DEFAULT 0.0, starting_trad_contrib_annual REAL NOT NULL DEFAULT 0.0,
                starting_roth_hsa_contrib_annual REAL NOT NULL DEFAULT 0.0, starting_spending_annual REAL NOT NULL DEFAULT 0.0,
                joint_paycheck_p1_share_pct REAL NOT NULL DEFAULT {DEFAULT_JOINT_PAYCHECK_P1_SHARE_PCT},
                swr_target_pct REAL NOT NULL DEFAULT {DEFAULT_SWR_TARGET_PCT}, ss_annual_fra REAL NOT NULL DEFAULT {DEFAULT_SS_ANNUAL_FRA_P1},
                ss_claim_age INTEGER NOT NULL DEFAULT {DEFAULT_SS_CLAIM_AGE}, pension_annual REAL NOT NULL DEFAULT 0.0,
                pension_start_age INTEGER NOT NULL DEFAULT {DEFAULT_PENSION_START_AGE}, pension_end_age INTEGER NOT NULL DEFAULT {DEFAULT_PLAN_END_AGE},
                pension_has_cola INTEGER NOT NULL DEFAULT 0, has_partner INTEGER NOT NULL DEFAULT 1,
                person_2_name TEXT NOT NULL DEFAULT 'Person 2', spouse_birth_year INTEGER DEFAULT NULL,
                spouse_retirement_age INTEGER NOT NULL DEFAULT {DEFAULT_RETIREMENT_AGE_USER}, spouse_plan_end_age INTEGER NOT NULL DEFAULT {DEFAULT_PLAN_END_AGE},
                spouse_is_retired INTEGER NOT NULL DEFAULT 0, spouse_ss_annual_fra REAL NOT NULL DEFAULT {DEFAULT_SS_ANNUAL_FRA_P2},
                spouse_ss_claim_age INTEGER NOT NULL DEFAULT {DEFAULT_SS_CLAIM_AGE}, spouse_pension_annual REAL NOT NULL DEFAULT 0.0,
                spouse_pension_start_age INTEGER NOT NULL DEFAULT {DEFAULT_PENSION_START_AGE}, spouse_pension_end_age INTEGER NOT NULL DEFAULT {DEFAULT_PLAN_END_AGE},
                spouse_pension_has_cola INTEGER NOT NULL DEFAULT 0, profile_configured INTEGER NOT NULL DEFAULT 0,
                onboarding_completed INTEGER NOT NULL DEFAULT 0, aca_benchmark_premium REAL NOT NULL DEFAULT {DEFAULT_ACA_BENCHMARK_PREMIUM},
                prior_2yr_magi REAL NOT NULL DEFAULT 0.0, prior_1yr_magi REAL NOT NULL DEFAULT 0.0,
                legacy_tax_rate REAL NOT NULL DEFAULT {DEFAULT_LEGACY_TAX_RATE_DEC},
                optimization_goal TEXT NOT NULL DEFAULT '{DEFAULT_OPTIMIZATION_GOAL}', enable_sepp INTEGER NOT NULL DEFAULT 0,
                do_conversions INTEGER NOT NULL DEFAULT {1 if DEFAULT_DO_CONVERSIONS else 0},
                extend_senior_bonus INTEGER NOT NULL DEFAULT {1 if DEFAULT_EXTEND_SENIOR_BONUS else 0},
                inflation_rate REAL NOT NULL DEFAULT {DEFAULT_INFLATION_RATE},
                projection_dollars_mode TEXT NOT NULL DEFAULT '{DEFAULT_PROJECTION_DOLLARS_MODE}',
                spending_policy TEXT NOT NULL DEFAULT 'fixed', swr_adjustment REAL NOT NULL DEFAULT {CALC_DEFAULT_SWR_ADJUSTMENT},
                change_cap_upper REAL NOT NULL DEFAULT {CALC_DEFAULT_CHANGE_CAP_UPPER}, change_cap_lower REAL NOT NULL DEFAULT {CALC_DEFAULT_CHANGE_CAP_LOWER},
                withdrawal_floor REAL NOT NULL DEFAULT {CALC_DEFAULT_WITHDRAWAL_FLOOR}, mc_runs INTEGER NOT NULL DEFAULT {DEFAULT_MC_RUNS},
                slippage_rate_pct REAL NOT NULL DEFAULT {DEFAULT_SLIPPAGE_RATE_PCT},
                trend_strategy_overrides_json TEXT NOT NULL DEFAULT '{{}}', return_haircut TEXT NOT NULL DEFAULT '0%',
                retirement_return_basis TEXT NOT NULL DEFAULT '{DEFAULT_RETIREMENT_RETURN_BASIS}',
                trend_rule TEXT NOT NULL DEFAULT 'none', defensive_sweep_ticker TEXT NOT NULL DEFAULT '{DEFAULT_DEFENSIVE_SWEEP_TICKER}',
                market_poll_interval TEXT NOT NULL DEFAULT '{DEFAULT_MARKET_POLL_INTERVAL}',
                intraday_poll_interval TEXT NOT NULL DEFAULT '{DEFAULT_INTRADAY_POLL_INTERVAL}',
                projection_poll_interval TEXT NOT NULL DEFAULT '{DEFAULT_PROJECTION_POLL_INTERVAL}',
                daily_update_time TEXT NOT NULL DEFAULT '{DEFAULT_DAILY_UPDATE_TIME}',
                user_timezone TEXT NOT NULL DEFAULT '{DEFAULT_USER_TIMEZONE}',
                enable_simplefin INTEGER NOT NULL DEFAULT {1 if DEFAULT_ENABLE_SIMPLEFIN else 0},
                tracked_market_tickers TEXT NOT NULL DEFAULT '{DEFAULT_TRACKED_MARKET_TICKERS}',
                gdrive_sync_path TEXT NOT NULL DEFAULT '', last_seen_auto_stage INTEGER DEFAULT NULL,
                version INTEGER NOT NULL DEFAULT 1, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS portfolios (
                id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, strategy_source TEXT NOT NULL DEFAULT '',
                is_primary INTEGER NOT NULL DEFAULT 0, sort_order INTEGER NOT NULL DEFAULT 0,
                version INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS accounts (
                id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, account_type TEXT NOT NULL,
                owner TEXT NOT NULL DEFAULT 'person_1', is_closed INTEGER NOT NULL DEFAULT 0,
                portfolio_id TEXT DEFAULT NULL REFERENCES portfolios(id), institution TEXT NOT NULL DEFAULT '',
                apy_yield REAL NOT NULL DEFAULT 0.0, notes TEXT NOT NULL DEFAULT '',
                csv_column_mapping_json TEXT NOT NULL DEFAULT '{{}}', last_reconciled_date TEXT NOT NULL DEFAULT '',
                last_statement_balance REAL DEFAULT NULL, last_download_start TEXT NOT NULL DEFAULT '',
                last_download_end TEXT NOT NULL DEFAULT '', last_download_ledger_bal REAL DEFAULT NULL,
                last_download_as_of TEXT NOT NULL DEFAULT '', last_download_positions_json TEXT NOT NULL DEFAULT '[]',
                is_inherited INTEGER NOT NULL DEFAULT 0, inherited_rule TEXT NOT NULL DEFAULT '',
                inherited_final_year INTEGER DEFAULT NULL, inherited_death_year INTEGER DEFAULT NULL,
                inherited_recalc_spouse INTEGER NOT NULL DEFAULT 0, inherited_initial_divisor REAL DEFAULT NULL,
                is_employer_plan INTEGER NOT NULL DEFAULT 0,
                is_deductible_mortgage INTEGER NOT NULL DEFAULT 0 CHECK (is_deductible_mortgage IN (0, 1)),
                simplefin_account_id TEXT DEFAULT NULL, version INTEGER NOT NULL DEFAULT 1, updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_accounts_portfolio ON accounts(portfolio_id);
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, account_id INTEGER NOT NULL, posted_date TEXT NOT NULL,
                tx_type TEXT NOT NULL DEFAULT 'cash_out', payee TEXT NOT NULL, amount REAL NOT NULL DEFAULT 0.0,
                category TEXT NOT NULL DEFAULT 'essential', ticker TEXT NOT NULL DEFAULT '',
                asset_class TEXT NOT NULL DEFAULT 'cash', shares_delta REAL NOT NULL DEFAULT 0.0,
                price_per_share REAL NOT NULL DEFAULT 0.0, fee REAL NOT NULL DEFAULT 0.0,
                cost_basis_delta REAL NOT NULL DEFAULT 0.0, transfer_account_id INTEGER DEFAULT NULL,
                transfer_tx_id INTEGER DEFAULT NULL, reconciled INTEGER NOT NULL DEFAULT 0,
                is_split INTEGER NOT NULL DEFAULT 0, entry_source TEXT NOT NULL DEFAULT 'user_entered',
                reconcile_status TEXT NOT NULL DEFAULT 'active', superseded_by_tx_id INTEGER DEFAULT NULL,
                reconcile_bridge_window TEXT NOT NULL DEFAULT '', memo TEXT NOT NULL DEFAULT '',
                external_id TEXT DEFAULT NULL, raw_statement_fingerprint TEXT NOT NULL DEFAULT '',
                raw_statement_amount REAL DEFAULT NULL, fingerprint TEXT NOT NULL UNIQUE,
                version INTEGER NOT NULL DEFAULT 1, updated_at TEXT NOT NULL,
                FOREIGN KEY(account_id) REFERENCES accounts(id) ON DELETE CASCADE,
                FOREIGN KEY(transfer_account_id) REFERENCES accounts(id) ON DELETE SET NULL
            );
            CREATE INDEX IF NOT EXISTS idx_transactions_date ON transactions(posted_date);
            CREATE INDEX IF NOT EXISTS idx_transactions_account ON transactions(account_id);
            CREATE INDEX IF NOT EXISTS idx_transactions_ticker ON transactions(ticker);
            CREATE INDEX IF NOT EXISTS idx_transactions_raw_stmt_fp ON transactions(account_id, raw_statement_fingerprint);
            CREATE TABLE IF NOT EXISTS transaction_splits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id INTEGER NOT NULL REFERENCES transactions(id) ON DELETE CASCADE,
                split_order INTEGER NOT NULL DEFAULT 0, amount REAL NOT NULL, category TEXT NOT NULL,
                memo TEXT NOT NULL DEFAULT '', transfer_account_id INTEGER REFERENCES accounts(id) ON DELETE SET NULL,
                transfer_tx_id INTEGER REFERENCES transactions(id) ON DELETE SET NULL
            );
            CREATE INDEX IF NOT EXISTS idx_transaction_splits_tx ON transaction_splits(transaction_id);
            CREATE INDEX IF NOT EXISTS idx_transaction_splits_category ON transaction_splits(category);
            CREATE TABLE IF NOT EXISTS capex_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
                origin_type TEXT NOT NULL DEFAULT 'planned_future',
                funding_source TEXT NOT NULL DEFAULT 'standard' CHECK (funding_source IN ('standard', 'qcd')),
                owner TEXT NOT NULL DEFAULT 'person_1' CHECK (owner IN ('person_1', 'person_2')),
                funding_account_id INTEGER DEFAULT NULL REFERENCES accounts(id) ON DELETE SET NULL,
                cost REAL NOT NULL, start_year INTEGER NOT NULL, target_date TEXT NOT NULL DEFAULT '',
                created_date TEXT NOT NULL DEFAULT '', recurrence_years INTEGER NOT NULL DEFAULT 0,
                ongoing_annual_spend_delta REAL NOT NULL DEFAULT 0.0, end_year INTEGER DEFAULT NULL,
                max_cycles INTEGER DEFAULT NULL, linked_transaction_id INTEGER DEFAULT NULL,
                is_retired INTEGER NOT NULL DEFAULT 0, notes TEXT NOT NULL DEFAULT '',
                version INTEGER NOT NULL DEFAULT 1, updated_at TEXT NOT NULL,
                FOREIGN KEY(linked_transaction_id) REFERENCES transactions(id) ON DELETE SET NULL
            );
            CREATE INDEX IF NOT EXISTS idx_capex_items_funding_account ON capex_items(funding_account_id);
            CREATE TABLE IF NOT EXISTS portfolio_sleeves (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                portfolio_id TEXT NOT NULL DEFAULT '{PRIMARY_PORTFOLIO_ID}' REFERENCES portfolios(id),
                ticker TEXT NOT NULL, target_weight_pct REAL NOT NULL, trend_rule TEXT NOT NULL DEFAULT 'none',
                defensive_ticker TEXT NOT NULL DEFAULT 'CASH', sort_order INTEGER NOT NULL DEFAULT 0,
                version INTEGER NOT NULL DEFAULT 1, updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_portfolio_sleeves_portfolio ON portfolio_sleeves(portfolio_id, sort_order, id);
            CREATE TABLE IF NOT EXISTS saved_strategies (
                id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, sleeves_json TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            {CATEGORY_RULES_TABLE_DDL};
            CREATE TABLE IF NOT EXISTS payee_rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT, match_pattern TEXT NOT NULL UNIQUE,
                normalized_payee TEXT NOT NULL DEFAULT '', category TEXT NOT NULL,
                match_mode TEXT NOT NULL DEFAULT 'contains' CHECK (match_mode IN ('exact', 'contains')),
                source TEXT NOT NULL DEFAULT 'learned' CHECK (source IN ('learned', 'manual')),
                version INTEGER NOT NULL DEFAULT 1, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS market_prices (
                ticker TEXT NOT NULL, price_date TEXT NOT NULL, open_price REAL NOT NULL,
                close_price REAL NOT NULL, adj_close REAL NOT NULL,
                rf_rate REAL NOT NULL DEFAULT {FALLBACK_RISK_FREE_RATE},
                source TEXT NOT NULL DEFAULT 'eod' CHECK (source IN ('eod', 'archive_spot')),
                PRIMARY KEY (ticker, price_date)
            );
            CREATE TABLE IF NOT EXISTS market_ticker_backfill_status (
                ticker TEXT PRIMARY KEY, status TEXT NOT NULL, earliest_fetched_date TEXT NOT NULL DEFAULT '',
                detail TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS intraday_quotes (
                ticker TEXT NOT NULL, session_date TEXT NOT NULL, open_price REAL NOT NULL,
                last_price REAL NOT NULL, prev_close REAL NOT NULL, session_start_ts INTEGER NOT NULL,
                session_end_ts INTEGER NOT NULL, quote_ts INTEGER NOT NULL, fetched_at TEXT NOT NULL,
                PRIMARY KEY (ticker, session_date)
            );
            CREATE INDEX IF NOT EXISTS idx_intraday_quotes_session_date ON intraday_quotes(session_date);
            CREATE TABLE IF NOT EXISTS intraday_session_bars (
                ticker TEXT NOT NULL, session_date TEXT NOT NULL, bar_ts INTEGER NOT NULL,
                x_frac REAL NOT NULL, close_price REAL NOT NULL,
                PRIMARY KEY (ticker, session_date, bar_ts)
            );
            CREATE INDEX IF NOT EXISTS idx_intraday_session_bars_session_date ON intraday_session_bars(session_date);
            CREATE TABLE IF NOT EXISTS report_configs (
                report_id TEXT PRIMARY KEY, is_hidden INTEGER NOT NULL DEFAULT 0 CHECK (is_hidden IN (0, 1)),
                default_display_mode TEXT NOT NULL DEFAULT 'table' CHECK (default_display_mode IN ('table', 'chart', 'both')),
                default_chart_type TEXT NOT NULL DEFAULT 'grouped_bar', saved_filters_json TEXT NOT NULL DEFAULT '{{}}',
                sort_order INTEGER NOT NULL DEFAULT 100, version INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            {SS_CLAIMING_SWEEPS_DDL};
            {CASHFLOW_ENTRIES_VIEW_DDL};
            """
        )
        seed_primary_portfolio(conn)
        seed_canonical_categories_in_conn(conn, system_only=False)

        now = utc_now_iso()
        sys_row = conn.execute("SELECT id FROM system_state WHERE id = 1").fetchone()
        if not sys_row:
            conn.execute(
                """
                INSERT INTO system_state (
                    id, state_revision, last_mutation_type, last_mutation_at,
                    last_market_poll_at, last_projection_poll_at, app_version, migrated_at
                ) VALUES (1, 1, 'init', ?, '', ?, ?, '')
                """,
                (now, now, APP_VERSION),
            )

        prof_row = conn.execute("SELECT id FROM user_profile WHERE id = 1").fetchone()
        if not prof_row:
            curr_yr = user_today(DEFAULT_USER_TIMEZONE).year
            default_by1 = curr_yr - DEFAULT_PERSON_1_AGE
            default_by2 = curr_yr - DEFAULT_PERSON_2_AGE
            try:
                det = detect_life_stage(
                    age=DEFAULT_PERSON_1_AGE,
                    retirement_age=DEFAULT_RETIREMENT_AGE_USER,
                    is_retired=False,
                    has_partner=True,
                    spouse_age=DEFAULT_PERSON_2_AGE,
                    spouse_retirement_age=DEFAULT_RETIREMENT_AGE_USER,
                    spouse_is_retired=False,
                    birth_year=default_by1,
                    spouse_birth_year=default_by2,
                )
                init_stage = det["auto_detected_stage"]
            except Exception:
                init_stage = 1
            conn.execute(
                """
                INSERT INTO user_profile (
                    id, birth_year, spouse_birth_year, updated_at, last_seen_auto_stage
                ) VALUES (1, ?, ?, ?, ?)
                """,
                (default_by1, default_by2, now, init_stage),
            )


# ---------------------------------------------------------------------------
# System State & Revision Queries (Decision 15)
# ---------------------------------------------------------------------------
def get_system_state(db_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Returns the current monotonic `state_revision` and polling timestamps."""
    with get_db_connection(db_path=db_path, write=False) as conn:
        row = conn.execute("SELECT * FROM system_state WHERE id = 1").fetchone()
        if not row: raise RuntimeError("system_state table is uninitialized.")
        return dict(row)

def bump_state_revision(mutation_type: str, db_path: Optional[Union[str, Path]] = None, *, conn: Optional[sqlite3.Connection] = None) -> int:
    """Atomically increments `system_state.state_revision` once (reusing `conn` if active)."""
    if not mutation_type or not str(mutation_type).strip(): raise ValueError("mutation_type cannot be empty.")
    if conn is not None: return _bump_state_revision(conn, mutation_type)
    with get_db_connection(db_path=db_path, write=True) as active_conn:
        return _bump_state_revision(active_conn, mutation_type)

def update_polling_timestamp(poll_type: str, db_path: Optional[Union[str, Path]] = None, *, bump_revision: bool = True) -> Dict[str, Any]:
    """Updates `last_market_poll_at` or `last_projection_poll_at` and optionally bumps `state_revision`."""
    if poll_type not in ("market", "projection"): raise ValueError(f"Unsupported poll_type: {poll_type}")
    now = utc_now_iso()
    col = "last_market_poll_at" if poll_type == "market" else "last_projection_poll_at"
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute(f"UPDATE system_state SET {col} = ? WHERE id = 1", (now,))
        if bump_revision: _bump_state_revision(conn, f"poll_{poll_type}")
        return dict(conn.execute("SELECT * FROM system_state WHERE id = 1").fetchone())

def _read_external_source_flags_from_conn(conn: sqlite3.Connection) -> Dict[str, bool]:
    defaults = {"enable_simplefin": DEFAULT_ENABLE_SIMPLEFIN}
    try:
        prof_cols = {r["name"] for r in conn.execute("PRAGMA table_info(user_profile)").fetchall()}
        if "enable_simplefin" not in prof_cols: return defaults
        row = conn.execute("SELECT enable_simplefin FROM user_profile WHERE id = 1").fetchone()
        if not row: return defaults
    except sqlite3.Error:
        return defaults
    row_d = dict(row)
    return {"enable_simplefin": bool(row_d["enable_simplefin"]) if row_d.get("enable_simplefin") is not None else DEFAULT_ENABLE_SIMPLEFIN}


def _resolve_readonly_db_path(db_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolves `db_path` (including multi-file `active_datafile.json`) without creating files on disk."""
    if db_path is not None:
        return Path(db_path)
    base_dir = get_default_data_dir()
    env_db_path = os.environ.get("EBENEZER_DB_PATH", "").strip()
    multi_enabled = os.environ.get("EBENEZER_MULTI_FILE_ENABLED", "").strip() == "1"
    meta_path = base_dir / "active_datafile.json"
    if env_db_path and not multi_enabled and not meta_path.exists():
        return Path(env_db_path)
    if meta_path.is_file() and not meta_path.is_symlink():
        try:
            meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta_obj, dict):
                active_slug = str(meta_obj.get("active_slug") or "").strip()
                if re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", active_slug, flags=re.ASCII):
                    return base_dir / "files" / f"{active_slug}.db"
        except (OSError, ValueError):
            pass
    return get_default_db_path()


def _read_user_timezone_from_conn(conn: sqlite3.Connection) -> str:
    try:
        row = conn.execute("SELECT user_timezone FROM user_profile WHERE id = 1").fetchone()
        if row is not None and row["user_timezone"] is not None:
            return validate_user_timezone(row["user_timezone"])
    except (sqlite3.Error, ValueError):
        pass
    return DEFAULT_USER_TIMEZONE


def get_active_user_timezone(db_path: Optional[Union[str, Path]] = None, *, conn: Optional[sqlite3.Connection] = None) -> str:
    """Returns `user_profile.user_timezone` without creating an empty SQLite file."""
    if conn is not None: return _read_user_timezone_from_conn(conn)
    resolved_path = _resolve_readonly_db_path(db_path)
    if not resolved_path.is_file() or resolved_path.is_symlink() or resolved_path.stat().st_size == 0:
        return DEFAULT_USER_TIMEZONE
    with get_db_connection(db_path=resolved_path, write=False) as rconn:
        return _read_user_timezone_from_conn(rconn)

def get_external_source_flags(db_path: Optional[Union[str, Path]] = None, *, conn: Optional[sqlite3.Connection] = None) -> Dict[str, bool]:
    """Returns `{enable_simplefin}` from `user_profile` without creating an on-disk SQLite file."""
    if conn is not None: return _read_external_source_flags_from_conn(conn)
    resolved_path = Path(db_path) if db_path is not None else get_default_db_path()
    if not resolved_path.is_file() or resolved_path.stat().st_size == 0:
        return {"enable_simplefin": DEFAULT_ENABLE_SIMPLEFIN}
    with get_db_connection(db_path=resolved_path, write=False) as rconn:
        return _read_external_source_flags_from_conn(rconn)

def validate_iso_date(raw: Optional[str], field_name: str) -> Optional[str]:
    """Validates an optional ISO `YYYY-MM-DD` date string, returning `None` if blank."""
    if raw is None:
        return None
    clean = str(raw).strip()
    if not clean:
        return None
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", clean):
        raise ValueError(f"Invalid {field_name} '{raw}'. Expected YYYY-MM-DD.")
    try:
        date.fromisoformat(clean)
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name} '{raw}'. Expected YYYY-MM-DD.") from exc
    return clean


def count_unquoted_tabular_delimiters(line: str) -> Tuple[int, int]:
    """Counts unquoted tab (`\\t`) and comma (`,`) characters on a single line (`DRY-20`)."""
    in_quotes = False
    tab_count = 0
    comma_count = 0
    for ch in line:
        if ch == '"':
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch == "\t":
                tab_count += 1
            elif ch == ",":
                comma_count += 1
    return tab_count, comma_count


def sniff_tabular_delimiter(clean_text: str) -> str:
    """
    Canonical quote-aware CSV/TSV delimiter sniffer (`DRY-20`) shared across
    `ingestion.py`, `quicken_import.py`, and `import_diagnostics.py`.
    """
    sample_lines: List[str] = []
    for raw_line in clean_text.splitlines():
        if raw_line.strip():
            sample_lines.append(raw_line)
            if len(sample_lines) >= 15:
                break
    if not sample_lines:
        return ","

    delimited_lines = [
        ln for ln in sample_lines if count_unquoted_tabular_delimiters(ln) != (0, 0)
    ]
    probe_lines = delimited_lines[:6] if delimited_lines else sample_lines[:6]
    header_tabs, header_commas = count_unquoted_tabular_delimiters(probe_lines[0])
    if header_tabs == 0:
        return ","
    if header_tabs >= header_commas:
        return "\t"
    data_lines = probe_lines[1:]
    if data_lines and all(count_unquoted_tabular_delimiters(ln)[0] >= 1 for ln in data_lines):
        return "\t"
    return ","


def normalize_statement_date_str(raw_date: str) -> str:
    """Normalizes common CSV, OFX, and SimpleFIN date formats into `YYYY-MM-DD`."""
    s = raw_date.strip()
    if not s:
        raise ValueError("Transaction date cannot be empty.")

    m_ofx = re.match(
        r"^(\d{4})(\d{2})(\d{2})(?:\d{2,6}(?:[.:]\d+)?)?(?:\s*\[[^\]]*\]|Z|[+-]\d{2}:?\d{2})?$",
        s,
        re.IGNORECASE,
    )
    if m_ofx:
        candidate = f"{m_ofx.group(1)}-{m_ofx.group(2)}-{m_ofx.group(3)}"
        datetime.strptime(candidate, "%Y-%m-%d")
        return candidate

    date_head = re.split(r"[Tt\s]", s, maxsplit=1)[0].strip()
    raw_tail = s[len(date_head) :].lstrip("Tt ").strip()
    has_valid_ts_tail = not raw_tail or bool(
        re.match(
            r"^\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s*(?:AM|PM|Z|UTC|GMT|[+-]\d{2}:?\d{2}|\[[^\]]*\]))?$",
            raw_tail,
            re.IGNORECASE,
        )
    )
    candidates: List[str] = []
    if date_head and has_valid_ts_tail:
        candidates.append(date_head)
    s_12 = s[:12].strip()
    if s_12 and s_12 not in candidates and (len(s) <= 12 or has_valid_ts_tail or "," in s_12):
        candidates.append(s_12)

    for cand in candidates:
        for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%Y/%m/%d", "%d-%b-%Y", "%b %d, %Y"):
            try:
                return datetime.strptime(cand, fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue

    raise ValueError(
        f"Unrecognized transaction date format '{raw_date}'. Expected YYYY-MM-DD or MM/DD/YYYY."
    )


def validate_capex_funding_account_in_conn(
    conn: sqlite3.Connection,
    raw_funding_account_id: Any,
    funding_source: str = CAPEX_FUNDING_STANDARD,
) -> Optional[int]:
    """
    Validates `capex_items.funding_account_id`, strictly permitting only open (`is_closed == 0`),
    non-inherited `checking`, `savings`, `cash`, or `taxable` accounts (`None` allowed).
    """
    if raw_funding_account_id is None or (
        isinstance(raw_funding_account_id, str) and not raw_funding_account_id.strip()
    ):
        return None
    if isinstance(raw_funding_account_id, bool):
        raise ValueError("funding_account_id must be a positive integer or null.")
    if isinstance(raw_funding_account_id, numbers.Integral):
        aid = int(raw_funding_account_id)
    elif isinstance(raw_funding_account_id, str) and re.fullmatch(r"-?\d+", raw_funding_account_id.strip()):
        aid = int(raw_funding_account_id.strip())
    else:
        raise ValueError("funding_account_id must be a positive integer or null.")
    if aid <= 0:
        raise ValueError("funding_account_id must be a positive integer or null.")
    if str(funding_source or CAPEX_FUNDING_STANDARD).strip().lower() == CAPEX_FUNDING_QCD:
        raise ValueError(
            "Planned QCD items distribute directly from an IRA and cannot assign a cash or taxable funding account."
        )
    acct = conn.execute(
        "SELECT id, name, account_type, is_closed, is_inherited FROM accounts WHERE id = ?",
        (aid,),
    ).fetchone()
    if acct is None:
        raise ValueError(f"Funding account id={aid} does not exist.")
    if bool(acct["is_closed"]):
        raise ValueError(
            f"Hidden/closed account '{acct['name']}' cannot be selected as a Big Purchase funding account."
        )
    acct_type = str(acct["account_type"] or "").strip().lower()
    if bool(acct["is_inherited"]) or acct_type not in ELIGIBLE_CAPEX_FUNDING_ACCOUNT_TYPES:
        raise ValueError(
            f"Account '{acct['name']}' ({acct_type}) cannot hold deferred Big Purchase funds. "
            "Select an open Checking, Savings, Cash, or Taxable account (IRA, 401(k), HSA, and debt accounts are excluded)."
        )
    return aid


def list_capex_items(
    db_path: Optional[Union[str, Path]] = None,
    *,
    as_of_date: Optional[Union[str, date]] = None,
    now_utc: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    with get_db_connection(db_path=db_path, write=False) as conn:
        eff_tz = _read_user_timezone_from_conn(conn)
        eff_as_of = (
            as_of_date
            if as_of_date is not None
            else user_today(eff_tz, now_utc)
        )
        acct_rows = conn.execute(
            "SELECT id, name, account_type, is_closed, is_inherited FROM accounts"
        ).fetchall()
        acct_map = {int(r["id"]): dict(r) for r in acct_rows}
        rows = conn.execute(
            "SELECT * FROM capex_items ORDER BY start_year ASC, target_date ASC, id ASC"
        ).fetchall()
        res: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item[DecumulationKeys.IS_RETIRED] = bool(item[DecumulationKeys.IS_RETIRED])
            enrichment = evaluate_capex_item_sinking_fund(
                item, accounts_by_id=acct_map, as_of_date=eff_as_of
            )
            res.append({**item, **enrichment})
        return res


def normalize_capex_link_spec(raw_spec: Any) -> Optional[Dict[str, Any]]:
    """Validates an optional `capex_link` specification for register transaction Add/Edit."""
    if raw_spec is None:
        return None
    if not isinstance(raw_spec, Mapping):
        raise ValueError("capex_link must be a dictionary or null.")
    enabled = bool(raw_spec.get("enabled", True))
    if not enabled:
        return {"enabled": False}
    rec_y = int(raw_spec.get("recurrence_years") or 0)
    if rec_y < 0 or rec_y > 100:
        raise ValueError("capex_link.recurrence_years must be between 0 and 100.")
    delta_f = float(raw_spec.get("ongoing_annual_spend_delta") or 0.0)
    if not math.isfinite(delta_f):
        raise ValueError("capex_link.ongoing_annual_spend_delta must be finite.")
    raw_ey = raw_spec.get("end_year")
    end_y = int(raw_ey) if raw_ey is not None and str(raw_ey).strip() != "" else None
    if end_y is not None and (end_y < 1900 or end_y > 2200):
        raise ValueError("Stop repeating after year must be between 1900 and 2200.")
    raw_mc = raw_spec.get("max_cycles")
    max_c = int(raw_mc) if raw_mc is not None and str(raw_mc).strip() != "" else None
    if max_c is not None and (max_c < 1 or max_c > 100):
        raise ValueError("capex_link.max_cycles must be between 1 and 100.")
    has_faid = "funding_account_id" in raw_spec
    raw_faid = raw_spec.get("funding_account_id")
    if raw_faid is None or (isinstance(raw_faid, str) and not raw_faid.strip()):
        faid_val: Optional[int] = None
    elif isinstance(raw_faid, bool):
        raise ValueError("capex_link.funding_account_id must be a positive integer or null.")
    elif isinstance(raw_faid, numbers.Integral):
        faid_val = int(raw_faid)
        if faid_val <= 0:
            raise ValueError("capex_link.funding_account_id must be a positive integer or null.")
    elif isinstance(raw_faid, str) and re.fullmatch(r"-?\d+", raw_faid.strip()):
        faid_val = int(raw_faid.strip())
        if faid_val <= 0:
            raise ValueError("capex_link.funding_account_id must be a positive integer or null.")
    else:
        raise ValueError("capex_link.funding_account_id must be a positive integer or null.")
    raw_name = raw_spec.get("name")
    raw_notes = raw_spec.get("notes")
    return {
        "enabled": True,
        "name": str(raw_name).strip() if raw_name is not None else "",
        "recurrence_years": rec_y,
        "ongoing_annual_spend_delta": delta_f,
        "end_year": end_y,
        "max_cycles": max_c,
        "has_funding_account_id": has_faid,
        "funding_account_id": faid_val,
        "notes": str(raw_notes).strip() if raw_notes is not None else None,
    }


def sync_register_capex_link_in_conn(
    conn: sqlite3.Connection,
    *,
    transaction_id: int,
    posted_date_iso: str,
    payee: str,
    amount: float,
    cost_basis_delta: float,
    memo: str,
    now_iso: str,
    is_create: bool,
    capex_link: Any = None,
    has_capex_link_key: bool = False,
    legacy_recurrence_years: int = 0,
    legacy_ongoing_delta: float = 0.0,
    category_key: str = "",
    tx_type: Optional[str] = None,
    is_split: bool = False,
) -> bool:
    """
    Synchronizes a `register_linked` `capex_items` row for `transaction_id` on create or update
    (keeping `cost`, `start_year`, and `target_date` aligned with register `amount` and
    `posted_date` even when edited inline). Returns `True` if `transaction_id` has an active
    linked CapEx row afterward.
    """
    norm_spec = normalize_capex_link_spec(capex_link) if (is_create or has_capex_link_key) else None
    tx_t_norm = str(tx_type).strip().lower() if tx_type is not None else None
    tx_is_ineligible_type = bool(
        is_split
        or (
            tx_t_norm is not None
            and (
                tx_t_norm in SECURITY_TX_TYPES
                or tx_t_norm in ("transfer", "opening_cash", "balance_adjustment")
            )
        )
    )
    capex_cost = float(amount) if abs(float(amount)) > 1e-9 else (
        0.0 if tx_is_ineligible_type else -abs(float(cost_basis_delta))
    )
    posted_dt = str(posted_date_iso)[:10]
    start_yr = int(posted_dt[:4])

    if is_create:
        should_link = (
            bool(norm_spec["enabled"])
            if norm_spec is not None
            else (
                not tx_is_ineligible_type
                and abs(capex_cost) > 1e-9
                and (int(legacy_recurrence_years) > 0 or category_key == "capex")
            )
        )
        if not should_link:
            return False
        if tx_is_ineligible_type or abs(capex_cost) <= 1e-9:
            raise ValueError(
                "Only non-split cash_in or cash_out register entries with a non-zero amount can be linked to Big Purchases."
            )
        c_name = (norm_spec["name"] if norm_spec else "") or payee or "Big purchase"
        c_rec = int(norm_spec["recurrence_years"]) if norm_spec else int(legacy_recurrence_years)
        c_delta = (
            float(norm_spec["ongoing_annual_spend_delta"])
            if norm_spec
            else float(legacy_ongoing_delta)
        )
        c_end_yr = norm_spec["end_year"] if norm_spec else None
        if c_end_yr is not None and int(c_end_yr) < start_yr:
            raise ValueError(
                f"Stop repeating after year ({c_end_yr}) cannot be earlier than entry year ({start_yr})."
            )
        c_max_cyc = norm_spec["max_cycles"] if norm_spec else None
        c_faid = (
            validate_capex_funding_account_in_conn(
                conn, norm_spec["funding_account_id"], CAPEX_FUNDING_STANDARD
            )
            if (norm_spec and norm_spec["funding_account_id"] is not None)
            else None
        )
        c_notes = (
            norm_spec["notes"]
            if (norm_spec and norm_spec["notes"] is not None)
            else memo
        )
        conn.execute(
            """
            INSERT INTO capex_items (
                name, origin_type, funding_account_id, cost, start_year, target_date, created_date,
                recurrence_years, ongoing_annual_spend_delta, end_year, max_cycles,
                linked_transaction_id, is_retired, notes, version, updated_at
            ) VALUES (?, 'register_linked', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 1, ?)
            """,
            (
                c_name,
                c_faid,
                capex_cost,
                start_yr,
                posted_dt,
                posted_dt,
                c_rec,
                c_delta,
                c_end_yr,
                c_max_cyc,
                int(transaction_id),
                c_notes,
                now_iso,
            ),
        )
        return True

    linked_row = conn.execute(
        "SELECT * FROM capex_items WHERE linked_transaction_id = ? ORDER BY id ASC LIMIT 1",
        (int(transaction_id),),
    ).fetchone()
    if norm_spec is not None:
        if not norm_spec["enabled"]:
            conn.execute("DELETE FROM capex_items WHERE linked_transaction_id = ?", (int(transaction_id),))
            return False
        if tx_is_ineligible_type or abs(capex_cost) <= 1e-9:
            raise ValueError(
                "Only non-split cash_in or cash_out register entries with a non-zero amount can be linked to Big Purchases."
            )
        if norm_spec["end_year"] is not None and int(norm_spec["end_year"]) < start_yr:
            raise ValueError(
                f"Stop repeating after year ({norm_spec['end_year']}) cannot be earlier than entry year ({start_yr})."
            )
        c_name_u = norm_spec["name"] or payee or "Big purchase"
        c_notes_u = (
            norm_spec["notes"]
            if norm_spec["notes"] is not None
            else (str(linked_row["notes"] or "") if linked_row is not None else memo)
        )
        if norm_spec["has_funding_account_id"]:
            c_faid_u = validate_capex_funding_account_in_conn(
                conn, norm_spec["funding_account_id"], CAPEX_FUNDING_STANDARD
            )
        else:
            c_faid_u = (
                int(linked_row["funding_account_id"])
                if (linked_row is not None and linked_row["funding_account_id"] is not None)
                else None
            )
        if linked_row is not None:
            prev_cd = str(linked_row["created_date"] or "").strip()[:10]
            next_cd = min(prev_cd, posted_dt) if prev_cd else posted_dt
            conn.execute(
                """
                UPDATE capex_items
                SET name = ?, origin_type = 'register_linked', funding_source = 'standard',
                    funding_account_id = ?, cost = ?, start_year = ?, target_date = ?, created_date = ?,
                    recurrence_years = ?, ongoing_annual_spend_delta = ?, end_year = ?, max_cycles = ?,
                    is_retired = 0, notes = ?, version = version + 1, updated_at = ?
                WHERE id = ?
                """,
                (
                    c_name_u, c_faid_u, capex_cost, start_yr, posted_dt, next_cd,
                    int(norm_spec["recurrence_years"]), float(norm_spec["ongoing_annual_spend_delta"]),
                    norm_spec["end_year"], norm_spec["max_cycles"], c_notes_u, now_iso, int(linked_row["id"]),
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO capex_items (
                    name, origin_type, funding_account_id, cost, start_year, target_date, created_date,
                    recurrence_years, ongoing_annual_spend_delta, end_year, max_cycles,
                    linked_transaction_id, is_retired, notes, version, updated_at
                ) VALUES (?, 'register_linked', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 1, ?)
                """,
                (
                    c_name_u, c_faid_u, capex_cost, start_yr, posted_dt, posted_dt,
                    int(norm_spec["recurrence_years"]), float(norm_spec["ongoing_annual_spend_delta"]),
                    norm_spec["end_year"], norm_spec["max_cycles"], int(transaction_id), c_notes_u, now_iso,
                ),
            )
        return True

    if linked_row is not None:
        prev_cost = float(linked_row["cost"])
        sign_flipped = (prev_cost < 0.0 and capex_cost > 0.0) or (
            prev_cost > 0.0 and capex_cost < 0.0
        )
        if tx_is_ineligible_type or abs(capex_cost) <= 1e-9 or sign_flipped:
            conn.execute(
                "DELETE FROM capex_items WHERE linked_transaction_id = ? AND origin_type = 'register_linked'",
                (int(transaction_id),),
            )
            return False
        if linked_row["end_year"] is not None and int(linked_row["end_year"]) < start_yr:
            raise ValueError(
                f"Stop repeating after year ({linked_row['end_year']}) cannot be earlier than entry year ({start_yr})."
            )
        prev_cd_s = str(linked_row["created_date"] or "").strip()[:10]
        next_cd_s = min(prev_cd_s, posted_dt) if prev_cd_s else posted_dt
        if (
            abs(prev_cost - capex_cost) > 1e-6
            or int(linked_row["start_year"]) != start_yr
            or str(linked_row["target_date"] or "")[:10] != posted_dt
            or prev_cd_s != next_cd_s
        ):
            conn.execute(
                """
                UPDATE capex_items
                SET cost = ?, start_year = ?, target_date = ?, created_date = ?, version = version + 1, updated_at = ?
                WHERE linked_transaction_id = ?
                """,
                (capex_cost, start_yr, posted_dt, next_cd_s, now_iso, int(transaction_id)),
            )
        return True
    return False


def detach_linked_capex_items_in_conn(
    conn: sqlite3.Connection,
    *,
    now_iso: Optional[str] = None,
    transaction_id: Optional[int] = None,
    account_id: Optional[int] = None,
    clear_funding_account: bool = False,
) -> None:
    """
    Detaches `capex_items.linked_transaction_id` (transitioning `register_linked` items to
    `pre_existing_asset` and normalizing `is_retired = 2 -> 1`) scoped by `transaction_id`,
    `account_id`, or table-wide when both are `None`.
    """
    set_clauses = [
        "linked_transaction_id = NULL",
        "origin_type = CASE WHEN origin_type = 'register_linked' THEN 'pre_existing_asset' ELSE origin_type END",
        "is_retired = CASE WHEN is_retired = 2 THEN 1 ELSE is_retired END",
    ]
    params: List[Any] = []
    if clear_funding_account:
        set_clauses.append("funding_account_id = NULL")
    if now_iso is not None:
        set_clauses.extend(["version = version + 1", "updated_at = ?"])
        params.append(str(now_iso))

    if transaction_id is not None:
        where_sql = " WHERE linked_transaction_id = ?"
        params.append(int(transaction_id))
    elif account_id is not None:
        where_sql = " WHERE linked_transaction_id IN (SELECT id FROM transactions WHERE account_id = ?)"
        params.append(int(account_id))
    else:
        where_sql = ""

    conn.execute(f"UPDATE capex_items SET {', '.join(set_clauses)}{where_sql}", params)


def is_unclaimed_mirror_external_id(ext_id: Optional[str]) -> bool:
    ext_s = (ext_id or "").strip()
    if not ext_s:
        return False
    return (
        ext_s.startswith("transfer-mirror-")
        or ext_s.startswith("split-transfer-mirror-")
        or ":mirror:" in ext_s
        or ":split-mirror:" in ext_s
        or ext_s.startswith("md:xfr:")
        or ext_s.startswith("md:split-xfr:")
    )


def is_real_external_id(ext_id: Optional[str]) -> bool:
    ext_s = (ext_id or "").strip()
    if not ext_s:
        return False
    ext_low = ext_s.lower()
    if ext_low.startswith(
        ("occ:", "dl:", "matched-fp:", "opening-setup:", "transfer-mirror-", "split-transfer-mirror-", "md:xfr:", "md:split-xfr:")
    ):
        return False
    if "#occ:" in ext_low or ":mirror:" in ext_low or ":split-mirror:" in ext_low:
        return False
    return True


def upgrade_user_entry_row(
    conn: sqlite3.Connection,
    existing: sqlite3.Row,
    now: str,
    bump_revision: bool,
    raw_stmt_fp: str = "",
    raw_stmt_amt: Optional[float] = None,
) -> sqlite3.Row:
    conn.execute(
        """
        UPDATE transactions
        SET entry_source = ?,
            raw_statement_fingerprint = CASE WHEN COALESCE(raw_statement_fingerprint, '') = '' THEN ? ELSE raw_statement_fingerprint END,
            raw_statement_amount = COALESCE(raw_statement_amount, ?),
            version = version + 1,
            updated_at = ?
        WHERE id = ?
        """,
        (ENTRY_SOURCE_DOWNLOADED, raw_stmt_fp, raw_stmt_amt, now, int(existing["id"])),
    )
    if bump_revision:
        bump_state_revision("upgrade_user_entered_transaction", conn=conn)
    return conn.execute(
        "SELECT * FROM transactions WHERE id = ?",
        (int(existing["id"]),),
    ).fetchone()


def dedupe_or_upgrade_downloaded_tx_in_conn(
    conn: sqlite3.Connection,
    *,
    account_id: int,
    fp: str,
    dl_fp: str,
    raw_stmt_fp: str,
    alt_raw_stmt_fps: Optional[Sequence[str]] = None,
    is_dl_create: bool,
    allow_duplicate_skip: bool,
    occ: int,
    real_ext_id: Optional[str],
    is_security: bool,
    tx_type: str,
    ticker: str,
    shares_delta: float,
    incoming_amt: float,
    norm_date: str,
    raw_fp: Optional[str] = None,
    raw_dl_fp: Optional[str] = None,
    matched_fp_tokens: Optional[Sequence[str]] = None,
    bump_revision: bool = True,
    now: str = "",
) -> Tuple[Optional[sqlite3.Row], str, bool]:
    """
    Canonical dual-fingerprint deduplication and `user_entered -> downloaded` upgrade state
    machine (`DRY-17`) shared across `create_transaction` and `import_statement_transaction`.
    Returns `(existing_row, resolved_fp, upgraded_user_entry)`.
    """
    resolved_fp = fp
    existing = conn.execute("SELECT * FROM transactions WHERE fingerprint = ?", (resolved_fp,)).fetchone()
    upgrade_user_entry = False
    if existing is not None and is_dl_create:
        existing_src = str(existing["entry_source"] or ENTRY_SOURCE_USER_ENTERED).strip().lower()
        existing_status = str(existing["reconcile_status"] or RECONCILE_STATUS_ACTIVE).strip().lower()
        existing_dl = (
            conn.execute("SELECT * FROM transactions WHERE fingerprint = ?", (dl_fp,)).fetchone()
            if occ == 0
            else None
        )
        dl_active = (
            existing_dl is not None
            and str(existing_dl["reconcile_status"] or RECONCILE_STATUS_ACTIVE).strip().lower()
            != RECONCILE_STATUS_SUPERSEDED
        )
        if existing_src == ENTRY_SOURCE_USER_ENTERED:
            if dl_active:
                existing = existing_dl
            elif existing_status != RECONCILE_STATUS_SUPERSEDED and allow_duplicate_skip:
                upgrade_user_entry = True
            elif occ == 0 and existing_dl is None:
                existing = None
                resolved_fp = dl_fp
        elif existing_status == RECONCILE_STATUS_SUPERSEDED and allow_duplicate_skip and occ == 0:
            if dl_active:
                existing = existing_dl
            elif existing_dl is None:
                existing = None
                resolved_fp = dl_fp
    elif existing is None and is_dl_create and occ == 0:
        existing_dl = conn.execute(
            "SELECT * FROM transactions WHERE fingerprint = ? AND COALESCE(reconcile_status, 'active') != 'superseded'",
            (dl_fp,),
        ).fetchone()
        if existing_dl is not None:
            existing = existing_dl

    if existing is None and is_dl_create and allow_duplicate_skip and raw_fp is not None and raw_dl_fp is not None:
        raw_existing = conn.execute(
            "SELECT * FROM transactions WHERE fingerprint = ?",
            (raw_fp,),
        ).fetchone()
        if raw_existing is not None:
            raw_src = str(raw_existing["entry_source"] or ENTRY_SOURCE_USER_ENTERED).strip().lower()
            raw_status = str(raw_existing["reconcile_status"] or RECONCILE_STATUS_ACTIVE).strip().lower()
            raw_dl_row = (
                conn.execute("SELECT * FROM transactions WHERE fingerprint = ?", (raw_dl_fp,)).fetchone()
                if occ == 0
                else None
            )
            raw_dl_active = (
                raw_dl_row is not None
                and str(raw_dl_row["reconcile_status"] or RECONCILE_STATUS_ACTIVE).strip().lower()
                != RECONCILE_STATUS_SUPERSEDED
            )
            if raw_src == ENTRY_SOURCE_USER_ENTERED:
                if raw_dl_active:
                    existing = raw_dl_row
                elif raw_status != RECONCILE_STATUS_SUPERSEDED:
                    existing = raw_existing
                    upgrade_user_entry = True
            elif raw_status != RECONCILE_STATUS_SUPERSEDED:
                existing = raw_existing
        elif occ == 0:
            existing = conn.execute(
                "SELECT * FROM transactions WHERE fingerprint = ? AND COALESCE(reconcile_status, 'active') != 'superseded'",
                (raw_dl_fp,),
            ).fetchone()

    if existing is None and is_dl_create and allow_duplicate_skip:
        existing_ext = find_existing_statement_tx_in_conn(
            conn,
            account_id=int(account_id),
            raw_stmt_fp=raw_stmt_fp,
            alt_raw_stmt_fps=alt_raw_stmt_fps,
            occ=occ,
            real_ext_id=real_ext_id,
            is_security=is_security,
            tx_type=tx_type,
            ticker=ticker,
            shares_delta=shares_delta,
            incoming_amt=incoming_amt,
            norm_date=norm_date,
        )
        if existing_ext is not None:
            existing = existing_ext
            ext_src = str(existing["entry_source"] or ENTRY_SOURCE_USER_ENTERED).strip().lower()
            if ext_src == ENTRY_SOURCE_USER_ENTERED:
                upgrade_user_entry = True

    if existing is None and is_dl_create and allow_duplicate_skip and matched_fp_tokens:
        cand_tokens = [tok for tok in dict.fromkeys(matched_fp_tokens) if tok]
        if cand_tokens:
            ph_tok = ",".join("?" for _ in cand_tokens)
            existing = conn.execute(
                f"""
                SELECT * FROM transactions
                WHERE account_id = ?
                  AND external_id IN ({ph_tok})
                  AND COALESCE(reconcile_status, 'active') != 'superseded'
                LIMIT 1
                """,
                [int(account_id), *cand_tokens],
            ).fetchone()

    if existing is not None and allow_duplicate_skip and upgrade_user_entry:
        eff_now = now or utc_now_iso()
        existing = upgrade_user_entry_row(
            conn,
            existing,
            eff_now,
            bump_revision,
            raw_stmt_fp,
            round(float(incoming_amt), 2),
        )
    return existing, resolved_fp, upgrade_user_entry


TAX_SHELTERED_INVESTMENT_TYPES: frozenset[str] = frozenset({"traditional", "roth", "hsa"})


def resolve_clamped_inflation_rate(raw_inf: Any) -> float:
    """Clamps `inflation_rate` to `[CALC_MIN_INFLATION_RATE, CALC_MAX_INFLATION_RATE]`, falling back to `DEFAULT_INFLATION_RATE` when unset or non-finite."""
    if raw_inf is None or isinstance(raw_inf, bool):
        return DEFAULT_INFLATION_RATE
    try:
        parsed_inf = float(raw_inf)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_INFLATION_RATE
    if not math.isfinite(parsed_inf):
        return DEFAULT_INFLATION_RATE
    return max(CALC_MIN_INFLATION_RATE, min(CALC_MAX_INFLATION_RATE, parsed_inf))


def validate_optional_inherited_year(raw: Any, label: str) -> Optional[int]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool) or not isinstance(raw, numbers.Integral):
        raise ValueError(f"{label} must be an integer year between 1950 and 2150.")
    iv = int(raw)
    if not (1950 <= iv <= 2150):
        raise ValueError(f"{label} must be between 1950 and 2150; got {iv}.")
    return iv


def validate_optional_inherited_divisor(raw: Any) -> Optional[float]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool) or not isinstance(raw, numbers.Real):
        raise ValueError("inherited_initial_divisor must be a finite number >= 1.0.")
    dv = float(raw)
    if not math.isfinite(dv) or dv < 1.0 or dv > 120.0:
        raise ValueError(
            f"inherited_initial_divisor must be finite and between 1.0 and 120.0; got {dv}."
        )
    return round(dv, 4)


def validate_inherited_account_fields(
    account_type: str,
    is_inherited: bool,
    inherited_rule: str = BENEFICIARY_RULE_NONE,
    inherited_final_year: Optional[int] = None,
    inherited_death_year: Optional[int] = None,
    inherited_recalc_spouse: bool = False,
    inherited_initial_divisor: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Validates and normalizes Beneficiary (Inherited) IRA metadata for an account.
    Returns canonical SQLite column values ready for INSERT/UPDATE.
    """
    if not bool(is_inherited):
        return {
            "is_inherited": 0,
            "inherited_rule": BENEFICIARY_RULE_NONE,
            "inherited_final_year": None,
            "inherited_death_year": None,
            "inherited_recalc_spouse": 0,
            "inherited_initial_divisor": None,
        }

    norm_type = str(account_type or "").strip().lower()
    if norm_type not in INHERITABLE_ACCOUNT_TYPES:
        raise ValueError(
            f"Account type '{norm_type}' cannot be marked as an Inherited / Beneficiary IRA; "
            f"only {sorted(INHERITABLE_ACCOUNT_TYPES)} accounts are supported."
        )

    norm_rule = str(inherited_rule or "").strip().lower()
    valid_active_rules = (
        BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL,
        BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD,
        BENEFICIARY_RULE_LIFETIME_STRETCH,
    )
    if norm_rule not in valid_active_rules:
        raise ValueError(
            f"Invalid inherited_rule '{inherited_rule}'. Expected one of {list(valid_active_rules)}."
        )

    if norm_type == ACCOUNT_TYPE_ROTH and norm_rule == BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD:
        raise ValueError(
            "Inherited Roth IRAs do not require annual RMDs during years 1-9; "
            "select 'ten_year_no_annual' or 'lifetime_stretch'."
        )

    fy = validate_optional_inherited_year(inherited_final_year, "inherited_final_year")
    dy = validate_optional_inherited_year(inherited_death_year, "inherited_death_year")
    div_val = validate_optional_inherited_divisor(inherited_initial_divisor)
    recalc_int = 1 if bool(inherited_recalc_spouse) else 0

    if norm_rule == BENEFICIARY_RULE_TEN_YEAR_NO_ANNUAL:
        if fy is None:
            raise ValueError("inherited_final_year is required for the 10-Year Rule.")
        if dy is not None and dy >= fy:
            raise ValueError(
                f"inherited_death_year ({dy}) must be earlier than inherited_final_year ({fy})."
            )
        return {
            "is_inherited": 1,
            "inherited_rule": norm_rule,
            "inherited_final_year": fy,
            "inherited_death_year": dy,
            "inherited_recalc_spouse": 0,
            "inherited_initial_divisor": None,
        }

    if norm_rule == BENEFICIARY_RULE_TEN_YEAR_ANNUAL_RMD:
        if fy is None:
            raise ValueError("inherited_final_year is required for the 10-Year Rule with annual RMDs.")
        if dy is None:
            raise ValueError("inherited_death_year is required for the 10-Year Rule with annual RMDs.")
        if dy >= fy:
            raise ValueError(
                f"inherited_death_year ({dy}) must be earlier than inherited_final_year ({fy})."
            )
        return {
            "is_inherited": 1,
            "inherited_rule": norm_rule,
            "inherited_final_year": fy,
            "inherited_death_year": dy,
            "inherited_recalc_spouse": 0,
            "inherited_initial_divisor": div_val,
        }

    if dy is None:
        raise ValueError("inherited_death_year is required for Lifetime Stretch Beneficiary IRAs.")
    return {
        "is_inherited": 1,
        "inherited_rule": norm_rule,
        "inherited_final_year": None,
        "inherited_death_year": dy,
        "inherited_recalc_spouse": recalc_int,
        "inherited_initial_divisor": None if recalc_int else div_val,
    }


def validate_apy_yield_decimal(raw_val: Any, field_label: str = "apy_yield") -> float:
    if raw_val is None:
        return 0.0
    if isinstance(raw_val, bool) or not isinstance(raw_val, numbers.Real):
        raise ValueError(f"{field_label} must be a finite number.")
    try:
        fv = float(raw_val)
    except OverflowError as exc:
        raise ValueError(f"{field_label} must be finite.") from exc
    if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
        raise ValueError(
            f"{field_label} must be a decimal rate between 0.0 and 1.0 (e.g., 0.045 for 4.5%); got {raw_val!r}."
        )
    return fv


def normalize_itemized_deduction_mode(raw_val: Any, *, strict: bool = True) -> str:
    if raw_val is None or isinstance(raw_val, bool) or not isinstance(raw_val, str):
        if strict:
            raise ValueError(
                f"Invalid itemized_deduction_mode {raw_val!r}. Expected one of {VALID_ITEMIZED_DEDUCTION_MODES}."
            )
        return DEFAULT_ITEMIZED_DEDUCTION_MODE
    clean = raw_val.strip().lower()
    if clean in VALID_ITEMIZED_DEDUCTION_MODES:
        return clean
    if strict:
        raise ValueError(
            f"Invalid itemized_deduction_mode {raw_val!r}. Expected one of {VALID_ITEMIZED_DEDUCTION_MODES}."
        )
    return DEFAULT_ITEMIZED_DEDUCTION_MODE


def normalize_future_state_code(raw_val: Any, *, strict: bool = True) -> str:
    if raw_val is None:
        return DEFAULT_FUTURE_STATE
    if isinstance(raw_val, bool) or not isinstance(raw_val, str):
        if strict:
            raise ValueError(f"Invalid future_state {raw_val!r}. Expected blank or a 2-letter US state/DC code.")
        return DEFAULT_FUTURE_STATE
    clean = raw_val.strip().upper()
    if not clean:
        return ""
    if clean in DEFAULT_STATE_RATES_BY_CODE:
        return clean
    if strict:
        raise ValueError(
            f"Invalid future_state {raw_val!r}. Expected blank or a valid 2-letter US state/DC code."
        )
    return ""


def validate_future_state_year(raw_val: Any) -> Optional[int]:
    if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
        return None
    if isinstance(raw_val, bool) or not isinstance(raw_val, numbers.Real):
        raise ValueError(
            f"future_state_year ({raw_val!r}) must be an integer between "
            f"{PROFILE_MIN_FUTURE_STATE_YEAR} and {PROFILE_MAX_FUTURE_STATE_YEAR}, or null."
        )
    fval = float(raw_val)
    if not math.isfinite(fval) or not fval.is_integer():
        raise ValueError(
            f"future_state_year ({raw_val!r}) must be an integer between "
            f"{PROFILE_MIN_FUTURE_STATE_YEAR} and {PROFILE_MAX_FUTURE_STATE_YEAR}, or null."
        )
    ival = int(fval)
    if not (PROFILE_MIN_FUTURE_STATE_YEAR <= ival <= PROFILE_MAX_FUTURE_STATE_YEAR):
        raise ValueError(
            f"future_state_year ({ival}) must be between "
            f"{PROFILE_MIN_FUTURE_STATE_YEAR} and {PROFILE_MAX_FUTURE_STATE_YEAR}."
        )
    return ival


def normalize_intraday_poll_interval(raw_val: Any, *, strict: bool = True) -> str:
    """Validates `intraday_poll_interval` against `'15m'`, `'1h'`, and `'Manual'`."""
    if raw_val is None or isinstance(raw_val, bool) or not isinstance(raw_val, str):
        if strict:
            raise ValueError(
                f"Invalid intraday_poll_interval '{raw_val!r}'. Expected one of {list(INTRADAY_POLL_INTERVALS.keys())}."
            )
        return DEFAULT_INTRADAY_POLL_INTERVAL
    clean = raw_val.strip()
    if clean in INTRADAY_POLL_INTERVALS:
        return clean
    if not strict:
        low = clean.lower()
        for canonical in INTRADAY_POLL_INTERVALS:
            if canonical.lower() == low:
                return canonical
        return DEFAULT_INTRADAY_POLL_INTERVAL
    raise ValueError(
        f"Invalid intraday_poll_interval '{clean}'. Expected one of {list(INTRADAY_POLL_INTERVALS.keys())}."
    )


def validate_plan_end_age_int(raw_val: Any, col_label: str = "Plan end age") -> int:
    if isinstance(raw_val, bool) or not isinstance(raw_val, numbers.Real):
        raise ValueError(
            f"{col_label} must be an integer between {PROFILE_MIN_PLAN_END_AGE} and {PROFILE_MAX_PLAN_END_AGE}."
        )
    f_end = float(raw_val)
    if not math.isfinite(f_end) or not f_end.is_integer():
        raise ValueError(
            f"{col_label} must be an integer between {PROFILE_MIN_PLAN_END_AGE} and {PROFILE_MAX_PLAN_END_AGE}."
        )
    end_int = int(f_end)
    if not (PROFILE_MIN_PLAN_END_AGE <= end_int <= PROFILE_MAX_PLAN_END_AGE):
        raise ValueError(
            f"{col_label} ({end_int}) must be between {PROFILE_MIN_PLAN_END_AGE} and {PROFILE_MAX_PLAN_END_AGE}."
        )
    return end_int


def validate_strict_profile_bool_int(raw_val: Any, col_name: str) -> int:
    """Enforces strict `bool` or integer `0`/`1` on profile boolean columns (`DRY-12`, `MF-38`)."""
    if isinstance(raw_val, bool):
        return 1 if raw_val else 0
    if isinstance(raw_val, int) and raw_val in (0, 1):
        return int(raw_val)
    raise ValueError(f"{col_name} must be a boolean.")



