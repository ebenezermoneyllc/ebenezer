"""
Row, Schema, Strict-JSON, Date, Split & Profile Validators for `ebenezer_backup_v1` Archives.
"""

import base64, copy, hashlib, json, math, numbers, re, sqlite3, uuid, zlib
from datetime import date
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from ebenezer.canonical_import import (
    CanonicalRegisterDraft,
    CanonicalSplitDraft,
    CanonicalStatementBatch,
)
from ebenezer.capex_engine import (
    normalize_capex_funding_source,
    normalize_capex_owner,
    resolve_default_capex_target_date,
)
from ebenezer.text_keys import normalize_display_text, normalize_text_key
from ebenezer.config import (
    ACCOUNT_OWNER_PERSON_1, APP_VERSION, ASSET_CLASS_CASH, BACKUP_DEFAULT_MAX_UPLOAD_MB,
    CANONICAL_SEED_CATEGORY_MAP, CAPEX_FUNDING_QCD, DEFAULT_DEFENSIVE_SWEEP_TICKER,
    DEFAULT_INTRADAY_POLL_INTERVAL, DEFAULT_MARKET_POLL_INTERVAL, DEFAULT_PERSON_1_AGE,
    DEFAULT_PERSON_2_AGE, DEFAULT_RETIREMENT_AGE_USER, DEFAULT_RETIREMENT_PLANNING_MODE,
    DEFAULT_TRACKED_MARKET_TICKERS, DEFAULT_USER_TIMEZONE, DecumulationKeys,
    ELIGIBLE_CAPEX_FUNDING_ACCOUNT_TYPES, ENTRY_SOURCE_USER_ENTERED, INVESTMENT_ACCOUNT_TYPES,
    LEGACY_IMPORT_CATEGORY_ALIASES, LEGACY_SPEND_TIER_TO_FLOW_GROUP, MARKET_POLL_INTERVALS,
    PRIMARY_PORTFOLIO_ID, PRIMARY_PORTFOLIO_NAME, RECONCILE_STATUS_ACTIVE, SECURITY_TX_TYPES,
    SPENDING_CATEGORY_FLOW_GROUPS, TAX_GROUP_FORM_8606_NONDEDUCTIBLE_IRA, TAX_GROUP_NONE,
    TX_TYPE_CASH_OUT, TX_TYPE_SHARES_IN, TX_TYPE_TRANSFER, USER_EDITABLE_CATEGORY_FLOW_GROUPS,
    VALID_ACCOUNT_TYPES, VALID_CAPEX_ORIGINS, VALID_CATEGORY_TAX_GROUPS, VALID_ENTRY_SOURCES,
    VALID_RECONCILE_STATUSES, VALID_TX_TYPES,
)
from ebenezer.db.accounts_and_portfolios import (
    normalize_deductible_mortgage_flag,
    normalize_download_positions_json,
    normalize_employer_plan_flag,
    normalize_simplefin_account_id,
    validate_account_owner,
    validate_and_normalize_sleeve_rows,
    validate_apy_yield_decimal,
    validate_inherited_account_fields,
)
from ebenezer.db.categories_and_payees import (
    CANONICAL_NON_SPEND_SEED_KEYS,
    CANONICAL_SYSTEM_CATEGORY_KEYS,
    PRESERVED_RETIREMENT_UNLINK_CATEGORIES,
    VALID_PAYEE_MATCH_MODES,
    VALID_PAYEE_RULE_SOURCES,
    normalize_category_key,
    normalize_spending_or_system_category,
    normalize_unlinked_transfer_fields,
    spend_tier_for_unselected_account_type,
    unselected_account_category,
    validate_payee_rule_category,
)
from ebenezer.db.connection import (
    infer_default_tax_group_for_category,
    utc_now_iso,
    validate_iso_date,
    validate_report_chart_type,
    validate_report_display_mode,
    validate_report_id,
)
from ebenezer.db.profile_and_quotes import (
    normalize_intraday_poll_interval,
    validate_and_normalize_user_profile_fields,
    validate_birth_year_int,
    validate_merged_profile_horizons,
)
from ebenezer.finance.date_utils import user_today, validate_user_timezone
from ebenezer.finance.decumulation_models import (
    detect_life_stage,
    normalize_retirement_planning_mode,
)
from ebenezer.finance.strategy_config import normalize_portfolio_strategy_source
from ebenezer.finance.strategy_config import (
    normalize_defensive_sweep_ticker,
    validate_and_merge_trend_strategies,
)
from ebenezer.finance.tax_engine import (
    normalize_filing_status,
    resolve_effective_has_partner,
)
from ebenezer.ticker_metadata import parse_tracked_market_tickers
from ebenezer.tx_type_inference import infer_tx_type, normalize_security_ticker


BACKUP_SCHEMA_VERSION: str = "ebenezer_backup_v1"
BACKUP_COMPRESSED_SCHEMA_VERSION: str = "ebenezer_backup_v1_gzip_b64"
CURRENT_BACKUP_SCHEMA_REVISION: int = 1
_SHA256_HEX_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
BackupSchemaMigrator = Callable[[Dict[str, Any]], Dict[str, Any]]
BACKUP_SCHEMA_MIGRATORS: Tuple[Tuple[int, int, BackupSchemaMigrator], ...] = ()


def unwrap_compressed_backup_envelope(
    payload: Any, *, max_decompressed_bytes: int = BACKUP_DEFAULT_MAX_UPLOAD_MB * 1024 * 1024
) -> Any:
    """Validates SHA-256 and stream-decompresses `ebenezer_backup_v1_gzip_b64` envelopes (<= `max_decompressed_bytes`)."""
    if not isinstance(payload, Mapping):
        return payload
    fmt = payload.get("format")
    if fmt == "ebenezer_backup_v1_gzip_b64_part":
        raise ValueError("Partial compressed backup chunk ('ebenezer_backup_v1_gzip_b64_part') cannot be imported directly; concatenate all gzip_b64_chunk parts into an 'ebenezer_backup_v1_gzip_b64' envelope.")
    if fmt != BACKUP_COMPRESSED_SCHEMA_VERSION:
        return payload
    if (isinstance(max_decompressed_bytes, bool) or not isinstance(max_decompressed_bytes, int) or max_decompressed_bytes <= 0):
        raise ValueError("max_decompressed_bytes must be a positive integer.")
    raw_sha, raw_b64 = payload.get("sha256"), payload.get("gzip_b64")
    if not isinstance(raw_sha, str) or not _SHA256_HEX_RE.fullmatch(raw_sha.strip()):
        raise ValueError("Invalid or missing 'sha256' checksum in compressed backup envelope.")
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise ValueError("Invalid or missing 'gzip_b64' payload in compressed backup envelope.")
    try: gz_bytes = base64.b64decode(raw_b64.strip(), validate=True)
    except ValueError as exc: raise ValueError(f"Invalid base64 'gzip_b64' in compressed backup envelope: {exc}") from exc
    if hashlib.sha256(gz_bytes).hexdigest().lower() != raw_sha.strip().lower():
        raise ValueError("Compressed backup SHA-256 checksum mismatch; payload may be truncated or corrupted.")
    dec, chunks, total = zlib.decompressobj(16 + zlib.MAX_WBITS), [], 0
    try:
        for pos in range(0, len(gz_bytes), 65536):
            if dec.eof: raise ValueError("Compressed backup contains unexpected trailing data after gzip stream.")
            out = dec.decompress(gz_bytes[pos : pos + 65536], max_decompressed_bytes - total + 1)
            total += len(out)
            if total > max_decompressed_bytes: raise ValueError(f"Decompressed backup exceeds {max_decompressed_bytes:,}-byte safety limit.")
            if out: chunks.append(out)
            if dec.eof and dec.unused_data: raise ValueError("Compressed backup contains unexpected trailing data after gzip stream.")
        tail = dec.flush()
        if tail:
            total += len(tail)
            if total > max_decompressed_bytes: raise ValueError(f"Decompressed backup exceeds {max_decompressed_bytes:,}-byte safety limit.")
            chunks.append(tail)
    except zlib.error as exc:
        raise ValueError(f"Corrupt gzip data in compressed backup envelope: {exc}") from exc
    if not dec.eof: raise ValueError("Compressed backup gzip stream is incomplete or truncated.")
    try: inner = parse_strict_json_str(b"".join(chunks).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid JSON inside compressed backup envelope: {exc}") from exc
    if not isinstance(inner, dict) or inner.get("schema") != BACKUP_SCHEMA_VERSION:
        raise ValueError(f"Compressed backup must decode to a '{BACKUP_SCHEMA_VERSION}' object.")
    return inner


def migrate_backup_dict(
    state_dict: Any,
    *,
    migrators: Sequence[Tuple[int, int, BackupSchemaMigrator]] = BACKUP_SCHEMA_MIGRATORS,
    current_revision: int = CURRENT_BACKUP_SCHEMA_REVISION,
) -> Dict[str, Any]:
    """
    Validates a `ebenezer_backup_v1` envelope (`schema`, `tables`, and `backup_schema_revision`),
    deep-copies input without mutating the caller's dictionary, executes contiguous sequential
    `(rev, rev + 1, fn)` forward migrators up to `current_revision`, and stamps
    `"backup_schema_revision": current_revision`.
    """
    if (
        isinstance(current_revision, bool)
        or not isinstance(current_revision, int)
        or current_revision < 1
    ):
        raise ValueError(
            f"Invalid current_revision {current_revision!r}: expected a positive integer >= 1."
        )

    state_dict = unwrap_compressed_backup_envelope(state_dict)
    if not isinstance(state_dict, dict) or "tables" not in state_dict:
        raise ValueError(
            "Invalid backup JSON file: expected an Ebenezer Money backup ('tables') or JSON archive ('all_items')."
        )
    schema_val = state_dict.get("schema")
    if schema_val != BACKUP_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported backup schema {schema_val!r}: expected '{BACKUP_SCHEMA_VERSION}'."
        )
    if not isinstance(state_dict.get("tables"), dict):
        raise ValueError("Invalid backup payload: 'tables' must be a dictionary.")

    if "backup_schema_revision" not in state_dict:
        rev = 1
    else:
        raw_rev = state_dict["backup_schema_revision"]
        if isinstance(raw_rev, bool) or not isinstance(raw_rev, int) or raw_rev < 1:
            raise ValueError(
                f"Invalid 'backup_schema_revision' {raw_rev!r}: expected a positive integer >= 1."
            )
        rev = int(raw_rev)

    if rev > current_revision:
        raise ValueError(
            f"Unsupported 'backup_schema_revision' {rev}: this build of Ebenezer Money (v{APP_VERSION}) "
            f"supports up to backup_schema_revision {current_revision}. "
            f"Upgrade Ebenezer Money to a newer release that supports backup_schema_revision {rev}."
        )

    step_by_from_rev: Dict[int, BackupSchemaMigrator] = {}
    for entry in migrators:
        if not isinstance(entry, tuple) or len(entry) != 3:
            raise ValueError(
                "Invalid backup migrator entry: expected a (from_rev, to_rev, migrator_fn) 3-tuple."
            )
        from_rev, to_rev, fn = entry
        if (
            isinstance(from_rev, bool)
            or not isinstance(from_rev, int)
            or isinstance(to_rev, bool)
            or not isinstance(to_rev, int)
            or from_rev < 1
        ):
            raise ValueError(
                f"Invalid backup migrator revisions ({from_rev!r} -> {to_rev!r}): expected positive integers >= 1."
            )
        if to_rev != from_rev + 1:
            raise ValueError(
                f"Non-contiguous backup migrator ({from_rev} -> {to_rev}): expected ({from_rev} -> {from_rev + 1})."
            )
        if not callable(fn):
            raise ValueError(
                f"Invalid backup migrator for revision {from_rev} -> {to_rev}: migrator must be callable."
            )
        if from_rev in step_by_from_rev:
            raise ValueError(
                f"Duplicate backup migrator registered for revision {from_rev} -> {to_rev}."
            )
        step_by_from_rev[from_rev] = fn

    for step_rev in range(rev, current_revision):
        if step_rev not in step_by_from_rev:
            raise ValueError(
                f"Non-contiguous backup migrator chain: missing migrator for revision "
                f"{step_rev} -> {step_rev + 1} while upgrading from revision {rev} to {current_revision}."
            )

    working: Dict[str, Any] = copy.deepcopy(state_dict)
    for step_rev in range(rev, current_revision):
        migrated = step_by_from_rev[step_rev](working)
        if not isinstance(migrated, dict) or not isinstance(migrated.get("tables"), dict):
            raise ValueError(
                f"Backup migrator {step_rev} -> {step_rev + 1} returned an invalid payload: expected dict with 'tables'."
            )
        if migrated.get("schema") != BACKUP_SCHEMA_VERSION:
            raise ValueError(
                f"Backup migrator {step_rev} -> {step_rev + 1} altered 'schema' to {migrated.get('schema')!r}."
            )
        migrated["backup_schema_revision"] = step_rev + 1
        working = migrated

    working["backup_schema_revision"] = current_revision
    return working


_CANONICAL_MARKET_POLL_BY_LOWER: Dict[str, str] = {
    key.lower(): key for key in MARKET_POLL_INTERVALS
}


def normalize_backup_market_poll_interval(prof_rec: Dict[str, Any]) -> str:
    """
    Validates `user_profile.market_poll_interval` strictly against canonical `MARKET_POLL_INTERVALS`
    (`'Daily'` or `'Manual'`, case-insensitive), defaulting to `DEFAULT_MARKET_POLL_INTERVAL` when
    omitted or `None` and raising `ValueError` on retired or unrecognized interval strings.
    """
    raw_mp = prof_rec.get("market_poll_interval")
    if raw_mp is None:
        return DEFAULT_MARKET_POLL_INTERVAL
    if isinstance(raw_mp, bool) or not isinstance(raw_mp, str):
        raise ValueError(
            f"Invalid market_poll_interval {raw_mp!r} in user_profile. "
            f"Expected one of {list(MARKET_POLL_INTERVALS.keys())}."
        )
    cand = raw_mp.strip()
    if not cand:
        return DEFAULT_MARKET_POLL_INTERVAL
    canonical = _CANONICAL_MARKET_POLL_BY_LOWER.get(cand.lower())
    if canonical is not None:
        return canonical
    raise ValueError(
        f"Invalid market_poll_interval '{cand}' in user_profile. "
        f"Expected one of {list(MARKET_POLL_INTERVALS.keys())}."
    )

def normalize_backup_portfolios(raw_records: Any, now: str) -> List[Dict[str, Any]]:
    """
    Validates and normalizes backup `portfolios` rows in pure Python prior to SQLite writes.
    Enforces the canonical primary invariant (`id == 'primary'`, `is_primary == 1`), rejects
    duplicate IDs or case-insensitive duplicate names, and prepends a canonical Primary Portfolio
    when upgrading legacy or secondary-only backups.
    """
    if not isinstance(raw_records, list):
        raise ValueError("Table 'portfolios' in backup payload must be a list.")

    seen_ids: Set[str] = set()
    seen_names: Set[str] = set()
    normalized: List[Dict[str, Any]] = []
    has_primary = False

    for p_idx, p_rec in enumerate(raw_records):
        if not isinstance(p_rec, dict):
            raise ValueError(f"Row {p_idx + 1} in 'portfolios' must be a JSON object.")

        raw_id_val = p_rec.get("id")
        p_id = str(raw_id_val).strip() if raw_id_val is not None else ""
        if not p_id:
            p_id = str(uuid.uuid4())

        raw_is_prim = p_rec.get("is_primary")
        if raw_is_prim is None:
            is_prim = 1 if p_id == PRIMARY_PORTFOLIO_ID else 0
        elif isinstance(raw_is_prim, bool):
            is_prim = 1 if raw_is_prim else 0
        elif isinstance(raw_is_prim, int) and raw_is_prim in (0, 1):
            is_prim = int(raw_is_prim)
        else:
            raise ValueError(
                f"portfolios row {p_idx + 1} has invalid is_primary={raw_is_prim!r}; expected bool or 0/1."
            )

        if is_prim == 1 and p_id != PRIMARY_PORTFOLIO_ID:
            if raw_id_val is None or not str(raw_id_val).strip():
                raise ValueError(
                    f"Primary portfolio must use canonical id '{PRIMARY_PORTFOLIO_ID}', got missing id."
                )
            raise ValueError(
                f"Primary portfolio must use canonical id '{PRIMARY_PORTFOLIO_ID}', got '{p_id}'."
            )
        if p_id == PRIMARY_PORTFOLIO_ID and raw_is_prim is not None and is_prim != 1:
            raise ValueError(
                f"Canonical portfolio '{PRIMARY_PORTFOLIO_ID}' must have is_primary=1."
            )

        if p_id in seen_ids:
            raise ValueError(f"Duplicate portfolio id '{p_id}' in backup.")
        seen_ids.add(p_id)

        p_name = normalize_display_text(p_rec.get("name"))
        if not p_name:
            raise ValueError(f"portfolios row {p_idx + 1} is missing 'name'.")
        if len(p_name) > 80:
            raise ValueError(f"Portfolio name '{p_name}' must be 80 characters or fewer.")
        p_name_key = normalize_text_key(p_name)
        if p_name_key in seen_names:
            raise ValueError(f"Duplicate portfolio name '{p_name}' in backup.")
        seen_names.add(p_name_key)

        if p_id == PRIMARY_PORTFOLIO_ID:
            if has_primary:
                raise ValueError("Multiple primary portfolios are not allowed in backup.")
            has_primary = True

        raw_so = p_rec.get("sort_order")
        if raw_so is not None:
            so = parse_merge_optional_int(raw_so, f"portfolios[{p_idx + 1}].sort_order")
            if so is None or so < 0:
                raise ValueError(f"portfolios row {p_idx + 1} sort_order must be non-negative.")
        else:
            so = p_idx

        raw_ver = p_rec.get("version")
        if raw_ver is not None:
            ver_parsed = parse_merge_optional_int(raw_ver, f"portfolios[{p_idx + 1}].version")
            ver = ver_parsed if ver_parsed is not None and ver_parsed >= 1 else 1
        else:
            ver = 1

        strat_source = normalize_portfolio_strategy_source(
            p_rec.get("strategy_source"), strict=True
        )

        normalized.append(
            {
                "id": p_id,
                "name": p_name,
                "strategy_source": strat_source,
                "is_primary": is_prim,
                "sort_order": so,
                "version": ver,
                "created_at": str(p_rec.get("created_at") or now),
                "updated_at": str(p_rec.get("updated_at") or now),
            }
        )

    if not has_primary:
        if normalize_text_key(PRIMARY_PORTFOLIO_NAME) in seen_names:
            raise ValueError(
                f"Secondary portfolio cannot use reserved name '{PRIMARY_PORTFOLIO_NAME}' when primary portfolio is omitted."
            )
        normalized.insert(
            0,
            {
                "id": PRIMARY_PORTFOLIO_ID,
                "name": PRIMARY_PORTFOLIO_NAME,
                "strategy_source": "",
                "is_primary": 1,
                "sort_order": 0,
                "version": 1,
                "created_at": now,
                "updated_at": now,
            },
        )

    return normalized


def reject_non_finite_json_constant(token: str) -> Any:
    """Rejects non-RFC-8259 `NaN`, `Infinity`, and `-Infinity` JSON tokens (`DRY-19`)."""
    raise ValueError(f"Non-finite JSON constant '{token}' is not allowed.")


def parse_strict_json_float(token: str) -> float:
    """Rejects overflowing (`1e400`) float literals during `json.loads` (`DRY-19`)."""
    try:
        val = float(token)
    except OverflowError as exc:
        raise ValueError(f"Overflowing JSON float literal '{token}' is not allowed.") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite JSON float literal '{token}' is not allowed.")
    return val


def parse_strict_json_str(raw_str: str) -> Any:
    return json.loads(
        raw_str,
        parse_constant=reject_non_finite_json_constant,
        parse_float=parse_strict_json_float,
    )


def validate_strict_backup_bool_int(
    raw_val: Any,
    field_name: str,
    *,
    default: int = 0,
    allow_retired_two: bool = False,
) -> int:
    """Enforces strict `bool` or integer `0`/`1` (or `2` on `capex_items.is_retired`) (`MF-38`)."""
    if raw_val is None:
        return int(default)
    if isinstance(raw_val, bool):
        return 1 if raw_val else 0
    allowed_ints = (0, 1, 2) if allow_retired_two else (0, 1)
    if isinstance(raw_val, int) and raw_val in allowed_ints:
        return int(raw_val)
    raise ValueError(
        f"{field_name} must be a boolean or integer in {allowed_ints}; got {raw_val!r}."
    )


def parse_merge_finite_float(
    raw_val: Any,
    field_name: str,
    *,
    default: Optional[float] = 0.0,
    allow_none: bool = False,
) -> Optional[float]:
    if raw_val is None or (allow_none and raw_val == ""):
        return default
    if isinstance(raw_val, bool) or not isinstance(raw_val, numbers.Real):
        raise ValueError(f"{field_name} must be a finite number.")
    try:
        f_val = float(raw_val)
    except OverflowError as exc:
        raise ValueError(f"{field_name} must be finite.") from exc
    if not math.isfinite(f_val):
        raise ValueError(f"{field_name} must be finite.")
    return f_val


def parse_merge_optional_int(raw_val: Any, field_name: str) -> Optional[int]:
    if raw_val is None:
        return None
    if isinstance(raw_val, bool):
        raise ValueError(f"{field_name} must be a valid integer.")
    if isinstance(raw_val, numbers.Integral):
        return int(raw_val)
    if isinstance(raw_val, numbers.Real):
        try:
            f_val = float(raw_val)
        except OverflowError as exc:
            raise ValueError(f"{field_name} must be a valid integer.") from exc
        if not math.isfinite(f_val) or not f_val.is_integer():
            raise ValueError(f"{field_name} must be a valid integer.")
        return int(f_val)
    try:
        return int(raw_val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must be a valid integer.") from exc


def validate_backup_iso_date_field(
    raw_val: Any,
    field_name: str,
    *,
    required: bool = False,
) -> str:
    """Validates an ISO `YYYY-MM-DD` (or ISO timestamp prefix) date field via `validate_iso_date`."""
    s = str(raw_val or "").strip()
    if not s:
        if required:
            raise ValueError(f"{field_name} is missing a valid YYYY-MM-DD date.")
        return ""
    cand = s[:10] if len(s) > 10 and s[10] in ("T", "t", " ") else s
    validated = validate_iso_date(cand, field_name)
    assert validated is not None
    return validated


def validate_backup_saved_strategy_row(
    rec: Dict[str, Any],
    row_idx: int,
    now_iso: str,
) -> Dict[str, Any]:
    """Canonical `saved_strategies` row validator shared across `merge` and `replace` (`DRY-18`, `MF-38`)."""
    ss_id = str(rec.get("id") or "").strip() or str(uuid.uuid4())
    ss_name = normalize_display_text(rec.get("name"))
    if not ss_name:
        raise ValueError(f"saved_strategies row {row_idx} is missing 'name'.")
    if len(ss_name) > 80:
        raise ValueError(f"saved_strategies row {row_idx} name must be 80 characters or fewer.")
    raw_sj = rec.get("sleeves_json")
    if isinstance(raw_sj, list):
        raw_sj = json.dumps(raw_sj, allow_nan=False)
    elif not isinstance(raw_sj, str) or not raw_sj.strip():
        raise ValueError(f"saved_strategies row {row_idx} is missing 'sleeves_json'.")
    try:
        parsed_sl = parse_strict_json_str(raw_sj)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"saved_strategies row {row_idx} has invalid sleeves_json: {exc}") from exc
    if not isinstance(parsed_sl, list) or not parsed_sl:
        raise ValueError(f"saved_strategies row {row_idx} 'sleeves_json' must be a non-empty list.")
    validated_sl = validate_and_normalize_sleeve_rows(
        parsed_sl,
        verify_eod_prices=False,
        context_label=f"saved_strategies row {row_idx}",
    )
    norm_sleeves = [
        {
            "ticker": sl["ticker"],
            "target_weight_pct": sl["target_weight_pct"],
            "trend_rule": sl["trend_rule"],
            "defensive_ticker": sl["defensive_ticker"],
        }
        for sl in validated_sl
    ]
    return {
        "id": ss_id,
        "name": ss_name,
        "sleeves_json": json.dumps(norm_sleeves, allow_nan=False),
        "created_at": str(rec.get("created_at") or now_iso),
        "updated_at": str(rec.get("updated_at") or now_iso),
    }


def validate_backup_portfolio_sleeves_table(
    raw_records: Any,
    *,
    known_pids: Set[str],
    fallback_primary_pid: str,
    now_iso: str,
    filter_pids: Optional[Set[str]] = None,
    preserve_explicit_ids: bool = True,
) -> List[Dict[str, Any]]:
    """
    Validates `portfolio_sleeves` per portfolio via `validate_and_normalize_sleeve_rows` (`DRY-18`, `MF-38`)
    across `replace`, `replace_accounts`, and `merge`, rejecting duplicate sleeve tickers, invalid
    `CASH`/`BIL` trend rules, unknown `portfolio_id`s, and non-`100%` weight sums.
    """
    if not isinstance(raw_records, list):
        raise ValueError("Table 'portfolio_sleeves' in backup payload must be a list.")
    grouped: Dict[str, List[Tuple[int, int, Dict[str, Any]]]] = {}
    for sl_idx, rec in enumerate(raw_records):
        if not isinstance(rec, dict):
            raise ValueError(f"Row {sl_idx + 1} in 'portfolio_sleeves' must be a JSON object.")
        pid = str(rec.get("portfolio_id") or "").strip() or fallback_primary_pid
        if filter_pids is not None and pid not in filter_pids:
            continue
        if pid not in known_pids:
            raise ValueError(
                f"portfolio_sleeves row {sl_idx + 1} references unknown portfolio_id '{pid}'."
            )
        raw_so = rec.get("sort_order")
        if raw_so is None:
            so_val = sl_idx
        else:
            parsed_so = parse_merge_optional_int(
                raw_so, f"portfolio_sleeves[{sl_idx + 1}].sort_order"
            )
            if parsed_so is None or parsed_so < 0:
                raise ValueError(f"portfolio_sleeves[{sl_idx + 1}].sort_order must be >= 0.")
            so_val = parsed_so
        parsed_id: Optional[int] = None
        if preserve_explicit_ids and rec.get("id") is not None:
            parsed_id = parse_merge_optional_int(rec["id"], f"portfolio_sleeves[{sl_idx + 1}].id")
            if parsed_id is not None and parsed_id <= 0:
                raise ValueError(f"portfolio_sleeves[{sl_idx + 1}].id must be a positive integer.")
        parsed_ver = 1
        if rec.get("version") is not None:
            ver_i = parse_merge_optional_int(rec["version"], f"portfolio_sleeves[{sl_idx + 1}].version")
            if ver_i is None or ver_i < 1:
                raise ValueError(f"portfolio_sleeves[{sl_idx + 1}].version must be >= 1.")
            parsed_ver = ver_i
        grouped.setdefault(pid, []).append(
            (
                so_val,
                sl_idx,
                {
                    **rec,
                    "_parsed_id": parsed_id,
                    "_parsed_so": so_val,
                    "_parsed_ver": parsed_ver,
                    "_parsed_upd": str(rec.get("updated_at") or now_iso),
                },
            )
        )

    out_rows: List[Dict[str, Any]] = []
    for pid, items in grouped.items():
        ordered_items = [entry[2] for entry in sorted(items, key=lambda t: (t[0], t[1]))]
        norm_group = validate_and_normalize_sleeve_rows(
            ordered_items,
            verify_eod_prices=False,
            context_label=f"portfolio_sleeves ({pid})",
        )
        for orig_entry, norm_sl in zip(ordered_items, norm_group):
            row_d: Dict[str, Any] = {
                "portfolio_id": pid,
                "ticker": norm_sl["ticker"],
                "target_weight_pct": norm_sl["target_weight_pct"],
                "trend_rule": norm_sl["trend_rule"],
                "defensive_ticker": norm_sl["defensive_ticker"],
                "sort_order": orig_entry["_parsed_so"],
                "version": orig_entry["_parsed_ver"],
                "updated_at": orig_entry["_parsed_upd"],
            }
            if orig_entry["_parsed_id"] is not None:
                row_d["id"] = orig_entry["_parsed_id"]
            out_rows.append(row_d)
    return out_rows


def validate_backup_category_rule_row(rec: Dict[str, Any], row_idx: int) -> Dict[str, Any]:
    """Canonical `category_rules` row validator shared across `merge` and `replace` (`DRY-3`)."""
    raw_ck = str(rec.get("category_key") or "").strip()
    if not raw_ck:
        raise ValueError(f"category_rules row {row_idx} is missing 'category_key'.")
    norm_ck = normalize_category_key(raw_ck)
    ck = LEGACY_IMPORT_CATEGORY_ALIASES.get(norm_ck, norm_ck)
    raw_disp = str(rec.get("display_name") or "")
    has_fg = "flow_group" in rec and rec.get("flow_group") is not None and str(rec.get("flow_group")).strip() != ""
    has_legacy_st = "spend_tier" in rec and rec.get("spend_tier") is not None and str(rec.get("spend_tier")).strip() != ""

    val_max = parse_merge_finite_float(
        rec.get("annual_max_dollars"),
        f"category_rules[{row_idx}].annual_max_dollars",
        default=None,
        allow_none=True,
    )
    if val_max is not None and val_max < 0.0:
        raise ValueError(f"annual_max_dollars cannot be negative on category_rules row {row_idx}.")

    seed = CANONICAL_SEED_CATEGORY_MAP.get(ck)
    if ck in CANONICAL_SYSTEM_CATEGORY_KEYS and seed is not None:
        if has_legacy_st or not has_fg:
            raise ValueError(f"'{norm_ck}' is a reserved system category and cannot be modified.")
        in_fg = str(rec.get("flow_group")).strip().lower()
        in_tg = str(rec.get("tax_group") or seed[2]).strip().lower()
        in_sys = validate_strict_backup_bool_int(
            rec.get("is_system", 1),
            f"category_rules[{row_idx}].is_system",
            default=1,
        )
        if in_fg != seed[1] or in_tg != seed[2] or val_max is not None or in_sys != 1:
            raise ValueError(f"'{norm_ck}' is a reserved system category and cannot be modified.")
        return {
            "category_key": ck,
            "display_name": raw_disp or seed[0],
            "flow_group": seed[1],
            "tax_group": seed[2],
            "annual_max_dollars": None,
            "is_system": 1,
        }

    in_sys_user = validate_strict_backup_bool_int(
        rec.get("is_system", 0),
        f"category_rules[{row_idx}].is_system",
        default=0,
    )
    if in_sys_user != 0:
        raise ValueError(f"Non-system category '{ck}' on category_rules row {row_idx} cannot set is_system=1.")

    if has_fg:
        fg = str(rec.get("flow_group")).strip().lower()
        if fg not in USER_EDITABLE_CATEGORY_FLOW_GROUPS:
            raise ValueError(
                f"Invalid flow_group '{fg}' on category_rules row {row_idx}. "
                f"Expected one of {sorted(USER_EDITABLE_CATEGORY_FLOW_GROUPS)}."
            )
    else:
        if ck in CANONICAL_NON_SPEND_SEED_KEYS:
            raise ValueError(
                f"'{norm_ck}' is a reserved system or inflow category and cannot be modified as a spending category."
            )
        raw_st = str(rec.get("spend_tier") or "essential").strip().lower()
        if raw_st not in LEGACY_SPEND_TIER_TO_FLOW_GROUP:
            raise ValueError(
                f"Invalid spend_tier '{raw_st}' on category_rules row {row_idx}. "
                f"Expected one of {sorted(LEGACY_SPEND_TIER_TO_FLOW_GROUP)}."
            )
        fg = LEGACY_SPEND_TIER_TO_FLOW_GROUP[raw_st]

    has_tg = "tax_group" in rec and rec.get("tax_group") is not None and str(rec.get("tax_group")).strip() != ""
    if has_tg:
        tg = str(rec.get("tax_group")).strip().lower()
        if tg not in VALID_CATEGORY_TAX_GROUPS:
            raise ValueError(
                f"Invalid tax_group '{tg}' on category_rules row {row_idx}. "
                f"Expected one of {sorted(VALID_CATEGORY_TAX_GROUPS)}."
            )
        if tg == TAX_GROUP_FORM_8606_NONDEDUCTIBLE_IRA:
            raise ValueError(
                f"tax_group '{TAX_GROUP_FORM_8606_NONDEDUCTIBLE_IRA}' on category_rules row {row_idx} "
                "is reserved for 'nondeductible_ira_contribution'."
            )
    else:
        tg = infer_default_tax_group_for_category(ck, raw_disp)

    if val_max is not None and fg not in SPENDING_CATEGORY_FLOW_GROUPS:
        raise ValueError(f"annual_max_dollars is only allowed on spending flow groups (row {row_idx}).")

    return {
        "category_key": ck,
        "display_name": raw_disp,
        "flow_group": fg,
        "tax_group": tg,
        "annual_max_dollars": round(val_max, 2) if val_max is not None else None,
        "is_system": 0,
    }


def validate_backup_payee_rule_row(rec: Dict[str, Any], row_idx: int) -> Dict[str, Any]:
    """Canonical `payee_rules` row validator shared across `merge` and `replace` (`DRY-3`)."""
    raw_mp = normalize_text_key(rec.get("match_pattern"))
    if not raw_mp or len(raw_mp) > 160:
        raise ValueError(
            f"payee_rules row {row_idx} requires a non-empty 'match_pattern' (<= 160 chars)."
        )
    norm_payee = normalize_display_text(rec.get("normalized_payee"))[:160].rstrip()
    raw_pr_cat = str(rec.get("category") or "").strip()
    if not raw_pr_cat:
        raise ValueError(f"payee_rules row {row_idx} is missing 'category'.")
    norm_pr_cat = normalize_category_key(raw_pr_cat)
    cat_key = validate_payee_rule_category(LEGACY_IMPORT_CATEGORY_ALIASES.get(norm_pr_cat, norm_pr_cat))
    raw_mm = str(rec.get("match_mode") or "contains").strip().lower()
    if raw_mm not in VALID_PAYEE_MATCH_MODES:
        raise ValueError(
            f"Invalid match_mode '{raw_mm}' on payee_rules row {row_idx}. "
            f"Expected one of {sorted(VALID_PAYEE_MATCH_MODES)}."
        )
    raw_ps = str(rec.get("source") or "learned").strip().lower()
    if raw_ps not in VALID_PAYEE_RULE_SOURCES:
        raise ValueError(
            f"Invalid source '{raw_ps}' on payee_rules row {row_idx}. "
            f"Expected one of {sorted(VALID_PAYEE_RULE_SOURCES)}."
        )
    return {
        "match_pattern": raw_mp,
        "normalized_payee": norm_payee,
        "category": cat_key,
        "match_mode": raw_mm,
        "source": raw_ps,
    }


def validate_backup_capex_row(
    rec: Dict[str, Any],
    row_idx: int,
    *,
    conn: sqlite3.Connection,
    now_iso: str,
    mapped_ltid: Optional[int],
    seen_linked_tids: Set[int],
    require_cost: bool,
    default_start_year: Optional[int] = None,
    today: Optional[date] = None,
) -> Dict[str, Any]:
    """Canonical `capex_items` row validator shared across `merge` and `replace` (`DRY-3`)."""
    cx_name = str(rec.get("name") or "").strip()
    if not cx_name:
        raise ValueError(f"capex_items row {row_idx} is missing a non-empty 'name'.")
    cx_orig = str(rec.get("origin_type") or "planned_future").strip().lower()
    if cx_orig not in VALID_CAPEX_ORIGINS:
        raise ValueError(
            f"Invalid origin_type '{cx_orig}' on capex_items row {row_idx}. "
            f"Expected one of {sorted(VALID_CAPEX_ORIGINS)}."
        )
    if mapped_ltid is not None:
        if mapped_ltid in seen_linked_tids:
            raise ValueError(
                f"Duplicate linked_transaction_id={mapped_ltid} across capex_items in backup."
            )
        seen_linked_tids.add(mapped_ltid)
    if cx_orig == "register_linked" and mapped_ltid is None:
        cx_orig = "pre_existing_asset"
    cx_fund = normalize_capex_funding_source(rec.get("funding_source"), allow_default=True)
    cx_owner = normalize_capex_owner(rec.get("owner"), allow_default=True)
    if cx_fund == CAPEX_FUNDING_QCD and cx_orig == "register_linked":
        raise ValueError(
            f"Invalid origin_type 'register_linked' on QCD capex_items row {row_idx}."
        )
    if ("cost" in rec and rec["cost"] is None) or (require_cost and "cost" not in rec):
        raise ValueError(f"capex_items[{row_idx}].cost cannot be null.")
    raw_cost_parsed = parse_merge_finite_float(
        rec.get("cost"),
        f"capex_items[{row_idx}].cost",
        default=0.0,
        allow_none=not require_cost,
    )
    cx_cost = float(raw_cost_parsed if raw_cost_parsed is not None else 0.0)
    if cx_fund == CAPEX_FUNDING_QCD:
        if cx_cost == 0.0:
            raise ValueError(f"Planned QCD capex_items row {row_idx} requires a non-zero cost.")
        cx_cost = -abs(cx_cost)
    cx_cost = round(cx_cost, 2)
    ong_d = round(
        float(
            parse_merge_finite_float(
                rec.get("ongoing_annual_spend_delta"),
                f"capex_items[{row_idx}].ongoing_annual_spend_delta",
                default=0.0,
            )
            or 0.0
        ),
        2,
    )
    raw_sy = (
        parse_merge_optional_int(rec.get("start_year"), f"capex_items[{row_idx}].start_year")
        if rec.get("start_year") is not None
        else default_start_year
    )
    cx_td = validate_iso_date(
        str(rec.get("target_date") or "").strip() or None,
        f"capex_items[{row_idx}].target_date",
    )
    if cx_td is None and mapped_ltid is not None:
        tx_dt_r = conn.execute(
            "SELECT SUBSTR(posted_date, 1, 10) AS dt FROM transactions WHERE id = ?",
            (int(mapped_ltid),),
        ).fetchone()
        if tx_dt_r is not None and tx_dt_r["dt"]:
            cx_td = str(tx_dt_r["dt"])[:10]
    if cx_td is None:
        if raw_sy is None:
            raise ValueError(
                f"capex_items row {row_idx} is missing 'start_year' or 'target_date'."
            )
        if not (1900 <= int(raw_sy) <= 2200):
            raise ValueError(
                f"capex_items[{row_idx}].start_year ({raw_sy}) must be between 1900 and 2200."
            )
        cx_td = resolve_default_capex_target_date(int(raw_sy), cx_orig, today=today)
    cx_sy = int(cx_td[:4])
    if not (1900 <= cx_sy <= 2200):
        raise ValueError(
            f"capex_items[{row_idx}].start_year ({cx_sy}) must be between 1900 and 2200."
        )
    rec_yrs = parse_merge_optional_int(
        rec.get("recurrence_years"), f"capex_items[{row_idx}].recurrence_years"
    )
    if rec_yrs is None:
        rec_yrs = 0
    if rec_yrs < 0 or rec_yrs > 100:
        raise ValueError(
            f"recurrence_years ({rec_yrs}) must be between 0 and 100 on capex_items row {row_idx}."
        )
    end_yr = parse_merge_optional_int(rec.get("end_year"), f"capex_items[{row_idx}].end_year")
    if end_yr is not None:
        if end_yr < cx_sy or end_yr > 2200:
            raise ValueError(
                f"end_year ({end_yr}) must be between start_year ({cx_sy}) and 2200 on capex_items row {row_idx}."
            )
    max_cyc = parse_merge_optional_int(rec.get("max_cycles"), f"capex_items[{row_idx}].max_cycles")
    if max_cyc is not None and (max_cyc < 1 or max_cyc > 100):
        raise ValueError(
            f"max_cycles ({max_cyc}) must be between 1 and 100 on capex_items row {row_idx}."
        )
    is_ret = validate_strict_backup_bool_int(
        rec.get("is_retired", 0),
        f"capex_items[{row_idx}].is_retired",
        default=0,
        allow_retired_two=True,
    )
    cx_cd = validate_iso_date(
        str(rec.get("created_date") or "").strip() or None,
        f"capex_items[{row_idx}].created_date",
    )
    if cx_cd is None:
        upd_s = str(rec.get("updated_at") or now_iso).strip()[:10]
        upd_clean = validate_iso_date(upd_s, f"capex_items[{row_idx}].updated_at") or now_iso[:10]
        cx_cd = min(upd_clean, cx_td) if cx_orig == "planned_future" else upd_clean
    return {
        "name": cx_name,
        "origin_type": cx_orig,
        "funding_source": cx_fund,
        "owner": cx_owner,
        "cost": cx_cost,
        "ongoing_annual_spend_delta": ong_d,
        "target_date": cx_td,
        "start_year": cx_sy,
        "recurrence_years": rec_yrs,
        "end_year": end_yr,
        "max_cycles": max_cyc,
        "is_retired": is_ret,
        "created_date": cx_cd,
        "linked_transaction_id": mapped_ltid,
        "notes": str(rec.get("notes") or ""),
    }


def validate_backup_account_row(
    rec: Dict[str, Any],
    row_idx: int,
    *,
    known_pids: Set[str],
    portfolio_id_remap: Dict[str, str],
    fallback_primary_pid: str,
    strict_unknown_pid: bool,
) -> Dict[str, Any]:
    """Canonical `accounts` row validator shared across `merge` and `replace` (`DRY-3`)."""
    a_name = str(rec.get("name") or "").strip()
    if not a_name:
        raise ValueError(f"Account row {row_idx} is missing a non-empty 'name'.")
    a_type = str(rec.get("account_type") or "").strip().lower()
    if a_type not in VALID_ACCOUNT_TYPES:
        raise ValueError(
            f"Invalid account_type '{rec.get('account_type')}' on account row {row_idx}. "
            f"Expected one of {sorted(VALID_ACCOUNT_TYPES)}."
        )
    owner_val = validate_account_owner(rec.get("owner", ACCOUNT_OWNER_PERSON_1), a_type)
    pid_val: Optional[str] = None
    if a_type in INVESTMENT_ACCOUNT_TYPES:
        raw_pid = str(rec.get("portfolio_id") or "").strip() or fallback_primary_pid
        mapped_pid = portfolio_id_remap.get(raw_pid, raw_pid)
        if mapped_pid not in known_pids:
            if strict_unknown_pid:
                raise ValueError(
                    f"Account row {row_idx} references unknown portfolio_id '{raw_pid}'."
                )
            pid_val = fallback_primary_pid
        else:
            pid_val = mapped_pid
    inh_flag_int = validate_strict_backup_bool_int(
        rec.get("is_inherited", 0), f"accounts[{row_idx}].is_inherited"
    )
    inh_recalc_int = validate_strict_backup_bool_int(
        rec.get("inherited_recalc_spouse", 0), f"accounts[{row_idx}].inherited_recalc_spouse"
    )
    if bool(inh_flag_int):
        inh_fields = validate_inherited_account_fields(
            account_type=a_type,
            is_inherited=True,
            inherited_rule=str(rec.get("inherited_rule") or ""),
            inherited_final_year=rec.get("inherited_final_year"),
            inherited_death_year=rec.get("inherited_death_year"),
            inherited_recalc_spouse=bool(inh_recalc_int),
            inherited_initial_divisor=rec.get("inherited_initial_divisor"),
        )
    else:
        if rec.get("inherited_initial_divisor") not in (None, ""):
            parse_merge_finite_float(
                rec.get("inherited_initial_divisor"),
                f"accounts[{row_idx}].inherited_initial_divisor",
                default=None,
                allow_none=True,
            )
        inh_fields = validate_inherited_account_fields(a_type, False)
    ic_int = validate_strict_backup_bool_int(
        rec.get("is_closed", 0), f"accounts[{row_idx}].is_closed"
    )
    emp_int = normalize_employer_plan_flag(
        a_type, bool(inh_fields["is_inherited"]), rec.get("is_employer_plan", 0), strict_bool_or_int01=True
    )
    ded_mort_int = normalize_deductible_mortgage_flag(
        a_type, rec.get("is_deductible_mortgage", 0), strict_bool_or_int01=True
    )
    sfin_id = normalize_simplefin_account_id(rec.get("simplefin_account_id"))
    apy_val = validate_apy_yield_decimal(rec.get("apy_yield"), f"accounts[{row_idx}].apy_yield")
    raw_cm = rec.get("csv_column_mapping_json")
    if raw_cm is None or raw_cm == "":
        csv_map_json = "{}"
    elif isinstance(raw_cm, dict):
        csv_map_json = json.dumps(raw_cm)
    elif isinstance(raw_cm, str):
        try:
            parsed_cm = parse_strict_json_str(raw_cm)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"Account row {row_idx} has invalid csv_column_mapping_json: {exc}") from exc
        if not isinstance(parsed_cm, dict):
            raise ValueError(f"Account row {row_idx} csv_column_mapping_json must decode to a JSON object.")
        csv_map_json = raw_cm.strip()
    else:
        raise ValueError(f"Account row {row_idx} csv_column_mapping_json must be a JSON string or object.")
    sb_v = parse_merge_finite_float(
        rec.get("last_statement_balance"), f"accounts[{row_idx}].last_statement_balance", default=None, allow_none=True
    )
    dlb_v = parse_merge_finite_float(
        rec.get("last_download_ledger_bal"), f"accounts[{row_idx}].last_download_ledger_bal", default=None, allow_none=True
    )
    return {
        "name": a_name,
        "account_type": a_type,
        "owner": owner_val,
        "is_closed": ic_int,
        "portfolio_id": pid_val,
        "institution": str(rec.get("institution") or ""),
        "apy_yield": apy_val,
        "notes": str(rec.get("notes") or ""),
        "csv_column_mapping_json": csv_map_json,
        "last_reconciled_date": validate_backup_iso_date_field(
            rec.get("last_reconciled_date"), f"accounts[{row_idx}].last_reconciled_date"
        ),
        "last_statement_balance": round(sb_v, 2) if sb_v is not None else None,
        "last_download_start": validate_backup_iso_date_field(
            rec.get("last_download_start"), f"accounts[{row_idx}].last_download_start"
        ),
        "last_download_end": validate_backup_iso_date_field(
            rec.get("last_download_end"), f"accounts[{row_idx}].last_download_end"
        ),
        "last_download_ledger_bal": round(dlb_v, 2) if dlb_v is not None else None,
        "last_download_as_of": validate_backup_iso_date_field(
            rec.get("last_download_as_of"), f"accounts[{row_idx}].last_download_as_of"
        ),
        "last_download_positions_json": normalize_download_positions_json(
            rec.get("last_download_positions_json", "[]"), strict=True
        ),
        **inh_fields,
        "is_employer_plan": emp_int,
        "is_deductible_mortgage": ded_mort_int,
        "simplefin_account_id": sfin_id,
    }


def validate_split_counterpart_links(conn: sqlite3.Connection) -> None:
    """Enforces that every `transaction_splits.transfer_tx_id` points to a flat (`is_split=0`) row (`P1-09`)."""
    bad = conn.execute(
        """
        SELECT ts.transaction_id, ts.transfer_tx_id, tx.id AS cid, COALESCE(tx.is_split, 0) AS cis
        FROM transaction_splits ts
        LEFT JOIN transactions tx ON tx.id = ts.transfer_tx_id
        WHERE ts.transfer_tx_id IS NOT NULL
          AND (tx.id IS NULL OR COALESCE(tx.is_split, 0) != 0)
        LIMIT 1
        """
    ).fetchone()
    if bad is not None:
        if bad["cid"] is None:
            raise ValueError(
                f"transaction_splits(transaction_id={bad['transaction_id']}) references missing transfer_tx_id={bad['transfer_tx_id']}."
            )
        raise ValueError(
            f"transaction_splits(transaction_id={bad['transaction_id']}) cannot link transfer_tx_id={bad['transfer_tx_id']} to an is_split=1 parent."
        )

def normalize_backup_tables_and_selective_accounts(
    tables_in: Dict[str, Any],
    *,
    is_moneydance_src: bool,
    norm_selected_ids: Optional[Set[str]],
    account_overrides: Optional[Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Synthesizes inline splits, assigns missing account IDs, and applies selective account filters."""
    if "report_configs" not in tables_in and "custom_report_configs" in tables_in:
        tables_in = {**tables_in, "report_configs": tables_in["custom_report_configs"]}
    # Support inline `splits` on transaction objects if `transaction_splits` table was omitted
    if not tables_in.get("transaction_splits") and isinstance(tables_in.get("transactions"), list):
        synthesized_splits: List[Dict[str, Any]] = []
        normalized_tx_rows: List[Any] = []
        explicit_inline_tids: List[int] = []
        for t_idx, t in enumerate(tables_in["transactions"]):
            if isinstance(t, dict) and t.get("id") is not None:
                parsed_t_id = parse_merge_optional_int(
                    t.get("id"), f"transactions[{t_idx + 1}].id"
                )
                if parsed_t_id is not None:
                    explicit_inline_tids.append(parsed_t_id)
        next_auto_tx_id = max(explicit_inline_tids, default=0) + 1
        for tx_idx, tx in enumerate(tables_in["transactions"]):
            if not isinstance(tx, dict):
                normalized_tx_rows.append(tx)
                continue
            tx_copy = dict(tx)
            parsed_tx_id = parse_merge_optional_int(
                tx_copy.get("id"), f"transactions[{tx_idx + 1}].id"
            )
            if parsed_tx_id is None:
                tx_copy["id"] = next_auto_tx_id
                next_auto_tx_id += 1
            else:
                tx_copy["id"] = parsed_tx_id
            inline_splits = tx_copy.pop("splits", None)
            if isinstance(inline_splits, list) and inline_splits:
                tx_copy["is_split"] = 1
                tx_copy["category"] = "split"
                for sp_idx, sp in enumerate(inline_splits):
                    if not isinstance(sp, dict):
                        raise ValueError(
                            f"Inline split {sp_idx + 1} on transaction {tx_copy['id']} must be an object."
                        )
                    raw_sp_amt = sp.get("amount")
                    if (
                        raw_sp_amt is None
                        or isinstance(raw_sp_amt, bool)
                        or not isinstance(raw_sp_amt, numbers.Real)
                        or not math.isfinite(float(raw_sp_amt))
                    ):
                        raise ValueError(
                            f"Inline split {sp_idx + 1} on transaction {tx_copy['id']} requires a finite numeric amount."
                        )
                    raw_sp_order = sp.get("split_order")
                    sp_order_val = (
                        parse_merge_optional_int(
                            raw_sp_order,
                            f"Inline split {sp_idx + 1} on transaction {tx_copy['id']} split_order",
                        )
                        if raw_sp_order is not None
                        else sp_idx
                    )
                    synthesized_splits.append(
                        {
                            "transaction_id": int(tx_copy["id"]),
                            "split_order": int(sp_order_val if sp_order_val is not None else sp_idx),
                            "amount": float(raw_sp_amt),
                            "category": str(sp.get("category") or "essential"),
                            "memo": str(sp.get("memo") or ""),
                            "transfer_account_id": sp.get("transfer_account_id"),
                            "transfer_tx_id": sp.get("transfer_tx_id"),
                        }
                    )
            normalized_tx_rows.append(tx_copy)
        if synthesized_splits:
            tables_in = {
                **tables_in,
                "transactions": normalized_tx_rows,
                "transaction_splits": synthesized_splits,
            }

    if not is_moneydance_src and isinstance(tables_in.get("accounts"), list):
        raw_accts_pre = tables_in["accounts"]
        parsed_aids_pre = [
            parse_merge_optional_int(a_d.get("id"), f"accounts[{a_i + 1}].id") if isinstance(a_d, dict) else None
            for a_i, a_d in enumerate(raw_accts_pre)
        ]
        if any(isinstance(a_d, dict) and p_id is None for a_d, p_id in zip(raw_accts_pre, parsed_aids_pre)):
            next_auto_aid = max((p for p in parsed_aids_pre if p is not None and p > 0), default=0) + 1
            norm_acct_rows: List[Any] = []
            for a_d, p_id in zip(raw_accts_pre, parsed_aids_pre):
                if isinstance(a_d, dict) and p_id is None:
                    norm_acct_rows.append({**a_d, "id": next_auto_aid})
                    next_auto_aid += 1
                else:
                    norm_acct_rows.append(a_d)
            tables_in = {**tables_in, "accounts": norm_acct_rows}

    # Support selective account import + overrides on standard Ebenezer Money JSON backups too
    if not is_moneydance_src and (
        norm_selected_ids is not None or account_overrides is not None
    ):
        raw_accts = list(tables_in.get("accounts") or [])
        raw_acct_by_id: Dict[int, Dict[str, Any]] = {}
        for a_idx, a in enumerate(raw_accts):
            if not isinstance(a, dict):
                continue
            parsed_aid = parse_merge_optional_int(a.get("id"), f"accounts[{a_idx + 1}].id")
            if parsed_aid is not None:
                raw_acct_by_id[parsed_aid] = a
        norm_sel = norm_selected_ids
        ovr_map = {
            str(k).strip(): (dict(v) if isinstance(v, dict) else {})
            for k, v in (account_overrides or {}).items()
        }
        kept_ids: Set[int] = set()
        new_accts: List[Dict[str, Any]] = []
        for a_idx, a in enumerate(raw_accts):
            if not isinstance(a, dict):
                continue
            parsed_aid = parse_merge_optional_int(a.get("id"), f"accounts[{a_idx + 1}].id")
            if parsed_aid is None:
                continue
            aid_str = str(parsed_aid)
            if norm_sel is not None and aid_str not in norm_sel:
                continue
            a_copy = dict(a)
            ovr = ovr_map.get(aid_str, {})
            if "account_type" in ovr and ovr["account_type"]:
                a_copy["account_type"] = str(ovr["account_type"]).strip().lower()
            if "owner" in ovr and ovr["owner"]:
                a_copy["owner"] = str(ovr["owner"]).strip().lower()
            if "is_closed" in ovr and ovr["is_closed"] is not None:
                a_copy["is_closed"] = 1 if bool(ovr["is_closed"]) else 0
            kept_ids.add(parsed_aid)
            new_accts.append(a_copy)

        raw_tx_acct_by_id: Dict[int, int] = {}
        all_raw_tx_ids: Set[int] = set()
        prelim_txs: List[Dict[str, Any]] = []
        kept_tx_ids: Set[int] = set()
        for tx_idx, tx in enumerate(list(tables_in.get("transactions") or [])):
            if not isinstance(tx, dict):
                continue
            parsed_tid = parse_merge_optional_int(tx.get("id"), f"transactions[{tx_idx + 1}].id")
            parsed_taid = parse_merge_optional_int(
                tx.get("account_id"), f"transactions[{tx_idx + 1}].account_id"
            )
            if parsed_tid is not None:
                all_raw_tx_ids.add(parsed_tid)
                if parsed_taid is not None:
                    raw_tx_acct_by_id[parsed_tid] = parsed_taid
            if parsed_taid is None or parsed_taid not in kept_ids:
                continue
            tx_copy = dict(tx)
            if parsed_tid is not None:
                kept_tx_ids.add(parsed_tid)
            prelim_txs.append(tx_copy)

        seeded_unselected_rules: Dict[str, str] = {}
        new_txs: List[Dict[str, Any]] = []
        for tx_idx, tx_copy in enumerate(prelim_txs):
            raw_ta = parse_merge_optional_int(
                tx_copy.get("transfer_account_id"),
                f"transactions[{tx_idx + 1}].transfer_account_id",
            )
            raw_ttx = parse_merge_optional_int(
                tx_copy.get("transfer_tx_id"),
                f"transactions[{tx_idx + 1}].transfer_tx_id",
            )
            raw_sup = parse_merge_optional_int(
                tx_copy.get("superseded_by_tx_id"),
                f"transactions[{tx_idx + 1}].superseded_by_tx_id",
            )
            eff_ta: Optional[int] = None
            if raw_ta is not None:
                eff_ta = raw_ta
            elif raw_ttx is not None:
                eff_ta = raw_tx_acct_by_id.get(raw_ttx)

            if eff_ta is not None and eff_ta not in kept_ids and eff_ta in raw_acct_by_id:
                tx_type_s = str(tx_copy.get("tx_type") or "").strip().lower()
                tx_cat_s = str(tx_copy.get("category") or "").strip().lower()
                tx_sym_s = str(tx_copy.get("ticker") or "").strip().upper()
                raw_is_split = tx_copy.get("is_split")
                if isinstance(raw_is_split, bool):
                    is_tx_split = raw_is_split
                else:
                    is_tx_split = bool(
                        parse_merge_optional_int(
                            raw_is_split,
                            f"transactions[{tx_idx + 1}].is_split",
                        )
                        or 0
                    )
                if (
                    not is_tx_split
                    and tx_type_s not in SECURITY_TX_TYPES
                    and (not tx_sym_s or tx_sym_s == "CASH")
                    and (tx_type_s == TX_TYPE_TRANSFER or tx_cat_s == "transfer")
                ):
                    unsel_acct = raw_acct_by_id[eff_ta]
                    unsel_name = str(unsel_acct.get("name") or "Unselected Account").strip()
                    acct_cat = unselected_account_category(unsel_name)
                    unsel_type = str(unsel_acct.get("account_type") or "").strip().lower()
                    def_tier = spend_tier_for_unselected_account_type(unsel_type)
                    amt_num = float(
                        parse_merge_finite_float(
                            tx_copy.get("amount"),
                            f"transactions[{tx_idx + 1}].amount",
                            default=0.0,
                        )
                        or 0.0
                    )
                    tx_copy["tx_type"] = infer_tx_type(
                        tx_type=TX_TYPE_TRANSFER,
                        amount=amt_num,
                        category=acct_cat,
                        transfer_account_id=None,
                        demote_unlinked_transfer=True,
                    )
                    if tx_cat_s in PRESERVED_RETIREMENT_UNLINK_CATEGORIES:
                        tx_copy["category"] = tx_cat_s
                    else:
                        tx_copy["category"] = acct_cat
                        if acct_cat not in seeded_unselected_rules:
                            seeded_unselected_rules[acct_cat] = def_tier
                tx_copy["transfer_account_id"] = None
                tx_copy["transfer_tx_id"] = None
            elif raw_ttx is not None and raw_ttx not in kept_tx_ids:
                tx_type_s = str(tx_copy.get("tx_type") or "").strip().lower()
                tx_sym_s = normalize_security_ticker(str(tx_copy.get("ticker") or ""))
                if tx_type_s not in SECURITY_TX_TYPES and not tx_sym_s:
                    amt_num = float(
                        parse_merge_finite_float(
                            tx_copy.get("amount"), f"transactions[{tx_idx + 1}].amount", default=0.0
                        )
                        or 0.0
                    )
                    tx_copy["tx_type"], tx_copy["category"] = normalize_unlinked_transfer_fields(
                        tx_type_s, amt_num, str(tx_copy.get("category") or ""), None
                    )
                tx_copy["transfer_account_id"] = None
                tx_copy["transfer_tx_id"] = None
            if raw_sup is not None and raw_sup not in kept_tx_ids:
                tx_copy["superseded_by_tx_id"] = None
            new_txs.append(tx_copy)

        new_splits: List[Dict[str, Any]] = []
        for sp_idx, sp in enumerate(list(tables_in.get("transaction_splits") or [])):
            if not isinstance(sp, dict):
                raise ValueError(
                    f"Row {sp_idx + 1} in 'transaction_splits' must be a JSON object."
                )
            parent_tid = parse_merge_optional_int(
                sp.get("transaction_id"),
                f"transaction_splits[{sp_idx + 1}].transaction_id",
            )
            if parent_tid is None:
                raise ValueError(
                    f"transaction_splits row {sp_idx + 1} is missing required field 'transaction_id'."
                )
            if parent_tid not in kept_tx_ids:
                if parent_tid in all_raw_tx_ids:
                    continue
                raise ValueError(
                    f"Orphan transaction_splits row references missing transaction_id={parent_tid}."
                )
            sp_copy = dict(sp)
            sp_t_acct = parse_merge_optional_int(
                sp_copy.get("transfer_account_id"),
                f"transaction_splits[{sp_idx + 1}].transfer_account_id",
            )
            sp_ttx = parse_merge_optional_int(
                sp_copy.get("transfer_tx_id"),
                f"transaction_splits[{sp_idx + 1}].transfer_tx_id",
            )
            if (
                sp_t_acct is not None
                and sp_t_acct not in kept_ids
                and sp_t_acct in raw_acct_by_id
            ):
                sp_cat_s = str(sp_copy.get("category") or "").strip().lower()
                if sp_cat_s in PRESERVED_RETIREMENT_UNLINK_CATEGORIES:
                    sp_copy["category"] = sp_cat_s
                else:
                    unsel_acct = raw_acct_by_id[sp_t_acct]
                    unsel_name = str(unsel_acct.get("name") or "Unselected Account").strip()
                    acct_cat = unselected_account_category(unsel_name)
                    unsel_type = str(unsel_acct.get("account_type") or "").strip().lower()
                    def_tier = spend_tier_for_unselected_account_type(unsel_type)
                    sp_copy["category"] = acct_cat
                    if acct_cat not in seeded_unselected_rules:
                        seeded_unselected_rules[acct_cat] = def_tier
                sp_copy["transfer_account_id"] = None
                sp_copy["transfer_tx_id"] = None
            elif sp_ttx is not None and sp_ttx not in kept_tx_ids:
                sp_cat_s = str(sp_copy.get("category") or "").strip().lower()
                sp_copy["category"] = (
                    sp_cat_s if sp_cat_s in PRESERVED_RETIREMENT_UNLINK_CATEGORIES else "transfer"
                )
                sp_copy["transfer_account_id"] = None
                sp_copy["transfer_tx_id"] = None
            new_splits.append(sp_copy)

        new_capex: List[Dict[str, Any]] = []
        for cx_idx, cx in enumerate(list(tables_in.get("capex_items") or [])):
            if not isinstance(cx, dict):
                continue
            cx_copy = dict(cx)
            linked_tid = parse_merge_optional_int(
                cx_copy.get("linked_transaction_id"),
                f"capex_items[{cx_idx + 1}].linked_transaction_id",
            )
            if linked_tid is not None and linked_tid not in kept_tx_ids:
                cx_copy["linked_transaction_id"] = None
                if str(cx_copy.get("origin_type") or "").strip().lower() == "register_linked":
                    cx_copy["origin_type"] = "pre_existing_asset"
                if str(cx_copy.get("is_retired") or "").strip() == "2":
                    cx_copy["is_retired"] = 1
            funding_aid = parse_merge_optional_int(
                cx_copy.get("funding_account_id"),
                f"capex_items[{cx_idx + 1}].funding_account_id",
            )
            if funding_aid is not None:
                kept_acct_map = {
                    int(parse_merge_optional_int(a.get("id"), "accounts.id") or 0): a
                    for a in new_accts
                    if isinstance(a, dict)
                }
                kept_fa = kept_acct_map.get(funding_aid)
                if (
                    kept_fa is None
                    or bool(kept_fa.get("is_closed", 0))
                    or bool(kept_fa.get("is_inherited", 0))
                    or str(kept_fa.get("account_type") or "").strip().lower()
                    not in ELIGIBLE_CAPEX_FUNDING_ACCOUNT_TYPES
                ):
                    cx_copy["funding_account_id"] = None
            new_capex.append(cx_copy)

        new_cat_rules = list(tables_in.get("category_rules") or [])
        if seeded_unselected_rules:
            existing_rule_keys: Set[str] = set()
            for r in new_cat_rules:
                if isinstance(r, dict) and str(r.get("category_key") or "").strip():
                    nk = normalize_category_key(str(r.get("category_key") or ""))
                    existing_rule_keys.add(LEGACY_IMPORT_CATEGORY_ALIASES.get(nk, nk))
            seed_now = utc_now_iso()
            for c_key, c_fg in sorted(seeded_unselected_rules.items()):
                if c_key not in existing_rule_keys:
                    new_cat_rules.append(
                        {
                            "category_key": c_key,
                            "flow_group": c_fg,
                            "tax_group": TAX_GROUP_NONE,
                            "annual_max_dollars": None,
                            "is_system": 0,
                            "version": 1,
                            "updated_at": seed_now,
                        }
                    )

        tables_in = {
            **tables_in,
            "accounts": new_accts,
            "transactions": new_txs,
            "transaction_splits": new_splits,
            "capex_items": new_capex,
            "category_rules": new_cat_rules,
        }
    return tables_in


def normalize_backup_spot_prices(
    spot_prices: Any,
) -> Tuple[List[Tuple[str, str, float]], Set[str]]:
    """Validates and normalizes backup `spot_prices` `[ticker, date, price]` triples."""
    normalized_spot_prices: List[Tuple[str, str, float]] = []
    spot_price_tickers: Set[str] = set()
    if spot_prices:
        if not isinstance(spot_prices, list):
            raise ValueError("'spot_prices' in backup JSON must be a list of [ticker, date, price] triples.")
        for sp_idx, sp_item in enumerate(spot_prices):
            if not isinstance(sp_item, (list, tuple)) or len(sp_item) != 3:
                raise ValueError(
                    f"'spot_prices' entry {sp_idx + 1} must be a [ticker, date, price] triple."
                )
            sp_sym = str(sp_item[0] or "").strip().upper()
            sp_dt_raw = str(sp_item[1] or "").strip()
            if not sp_sym or not sp_dt_raw:
                raise ValueError(
                    f"'spot_prices' entry {sp_idx + 1} has empty ticker or date."
                )
            sp_dt = validate_backup_iso_date_field(
                sp_dt_raw, f"spot_prices[{sp_idx + 1}].date", required=True
            )
            sp_price = float(
                parse_merge_finite_float(
                    sp_item[2],
                    f"spot_prices[{sp_idx + 1}].price",
                    default=None,
                    allow_none=False,
                )
            )
            if sp_price <= 0.0:
                raise ValueError(f"'spot_prices' entry {sp_idx + 1} price must be > 0.")
            normalized_spot_prices.append((sp_sym, sp_dt, sp_price))
            spot_price_tickers.add(sp_sym)
    return normalized_spot_prices, spot_price_tickers


def build_backup_canonical_batch(
    raw_transactions: Any,
    raw_splits: Any = None,
    *,
    spot_prices: Sequence[Tuple[str, str, float]] = (),
    acct_id_map: Optional[Mapping[int, int]] = None,
    default_entry_source: str = ENTRY_SOURCE_USER_ENTERED,
    strict_merge_positive_ids: bool = False,
    reject_explicit_null_numerics: bool = True,
) -> Tuple[CanonicalStatementBatch, Set[int]]:
    """Validates `ebenezer_backup_v1` `transactions`, `transaction_splits`, and `spot_prices` into `CanonicalStatementBatch`."""
    if not isinstance(raw_transactions, list):
        raise ValueError("Table 'transactions' in backup payload must be a list.")
    if raw_splits is not None and not isinstance(raw_splits, list):
        raise ValueError("Table 'transaction_splits' in backup payload must be a list.")

    splits_by_tid: Dict[int, List[Tuple[int, int, Dict[str, Any]]]] = {}
    for sp_idx, sp in enumerate(raw_splits or []):
        if not isinstance(sp, dict):
            raise ValueError(f"Row {sp_idx + 1} in 'transaction_splits' must be a JSON object.")
        sp_tid = parse_merge_optional_int(sp.get("transaction_id"), f"transaction_splits[{sp_idx + 1}].transaction_id")
        if sp_tid is None:
            raise ValueError(f"transaction_splits row {sp_idx + 1} is missing required field 'transaction_id'.")
        if strict_merge_positive_ids and sp_tid <= 0:
            raise ValueError(f"transaction_splits row {sp_idx + 1} 'transaction_id' must be a positive integer.")
        if not str(sp.get("category") or "").strip():
            raise ValueError(f"transaction_splits row {sp_idx + 1} is missing required field 'category'.")
        raw_sp_order = sp.get("split_order")
        sp_order_val = (
            parse_merge_optional_int(raw_sp_order, f"transaction_splits[{sp_idx + 1}].split_order")
            if raw_sp_order is not None
            else sp_idx
        )
        for opt_sp_col in ("transfer_account_id", "transfer_tx_id", "id"):
            parse_merge_optional_int(sp.get(opt_sp_col), f"transaction_splits[{sp_idx + 1}].{opt_sp_col}")
        splits_by_tid.setdefault(sp_tid, []).append((int(sp_order_val if sp_order_val is not None else sp_idx), sp_idx, sp))

    pre_explicit_tids: Set[int] = set()
    if not strict_merge_positive_ids:
        for r_idx, r_item in enumerate(raw_transactions):
            if isinstance(r_item, dict) and r_item.get("id") is not None:
                p_tid = parse_merge_optional_int(r_item.get("id"), f"transactions[{r_idx + 1}].id")
                if p_tid is not None:
                    pre_explicit_tids.add(p_tid)

    seen_explicit_tids: Set[int] = set()
    all_incoming_tx_ids: Set[int] = set()
    split_source_tids: Set[int] = set()
    canonical_drafts: List[CanonicalRegisterDraft] = []
    next_auto_replace_tid = 1

    for rec_idx, rec in enumerate(raw_transactions):
        if not isinstance(rec, dict):
            raise ValueError(f"Row {rec_idx + 1} in 'transactions' must be a JSON object.")
        lbl = f"transactions[{rec_idx + 1}]"
        rec_flag_int = validate_strict_backup_bool_int(rec.get("reconciled", 0), f"{lbl}.reconciled")
        is_split_int = validate_strict_backup_bool_int(rec.get("is_split", 0), f"{lbl}.is_split")
        parsed_tid = parse_merge_optional_int(rec.get("id"), f"{lbl}.id")
        if strict_merge_positive_ids and parsed_tid is not None and parsed_tid <= 0:
            raise ValueError(f"Transaction row {rec_idx + 1} 'id' must be a positive integer.")
        if is_split_int == 1 and parsed_tid is not None:
            split_source_tids.add(parsed_tid)

        if not strict_merge_positive_ids:
            for req_col in ("account_id", "posted_date"):
                if rec.get(req_col) is None or str(rec.get(req_col)).strip() == "":
                    raise ValueError(f"Transaction row {rec_idx + 1} is missing required field '{req_col}'.")

        raw_aid = parse_merge_optional_int(rec.get("account_id"), f"{lbl}.account_id")
        if acct_id_map is not None:
            if raw_aid is None or raw_aid not in acct_id_map:
                continue
            mapped_aid = int(acct_id_map[raw_aid])
        else:
            if raw_aid is None:
                raise ValueError(f"Transaction row {rec_idx + 1} is missing required field 'account_id'.")
            mapped_aid = int(raw_aid)

        if parsed_tid is not None:
            if parsed_tid in seen_explicit_tids:
                raise ValueError(f"Duplicate transaction id={parsed_tid} in backup.")
            seen_explicit_tids.add(parsed_tid)
            lookup_tid = parsed_tid
        elif strict_merge_positive_ids:
            lookup_tid = -(rec_idx + 1)
        else:
            while next_auto_replace_tid in pre_explicit_tids:
                next_auto_replace_tid += 1
            lookup_tid = next_auto_replace_tid
            next_auto_replace_tid += 1
        all_incoming_tx_ids.add(lookup_tid)
        if is_split_int == 1:
            split_source_tids.add(lookup_tid)

        p_date = validate_backup_iso_date_field(rec.get("posted_date"), f"{lbl}.posted_date", required=True)
        if "payee" in rec and rec["payee"] is None:
            raise ValueError(f"Transaction row {rec_idx + 1} 'payee' cannot be null.")
        payee_val = str(rec.get("payee") or "")
        if reject_explicit_null_numerics:
            for num_col in ("amount", "shares_delta", "price_per_share", "fee", "cost_basis_delta"):
                if num_col in rec and rec[num_col] is None:
                    raise ValueError(f"Transaction row {rec_idx + 1} '{num_col}' cannot be null.")

        tx_type_val = str(rec.get("tx_type") or TX_TYPE_CASH_OUT).strip().lower()
        if tx_type_val not in VALID_TX_TYPES:
            raise ValueError(f"Invalid tx_type '{rec.get('tx_type')}' on transaction row {rec_idx + 1}.")

        amt_val = float(parse_merge_finite_float(rec.get("amount"), f"{lbl}.amount", default=0.0) or 0.0)
        sym_val = str(rec.get("ticker") or "")
        sh_val = float(parse_merge_finite_float(rec.get("shares_delta"), f"{lbl}.shares_delta", default=0.0) or 0.0)
        price_val = float(parse_merge_finite_float(rec.get("price_per_share"), f"{lbl}.price_per_share", default=0.0) or 0.0)
        fee_val = float(parse_merge_finite_float(rec.get("fee"), f"{lbl}.fee", default=0.0) or 0.0)
        if "cost_basis_delta" in rec and rec["cost_basis_delta"] is not None:
            basis_val = float(parse_merge_finite_float(rec.get("cost_basis_delta"), f"{lbl}.cost_basis_delta", default=0.0) or 0.0)
        elif tx_type_val == TX_TYPE_SHARES_IN and abs(sh_val) > 0.0 and price_val > 0.0:
            basis_val = round(abs(sh_val) * price_val + fee_val, 2)
        else:
            basis_val = 0.0

        raw_es = rec.get("entry_source")
        entry_source_val = default_entry_source if (raw_es is None or str(raw_es).strip() == "") else str(raw_es).strip().lower()
        if entry_source_val not in VALID_ENTRY_SOURCES:
            raise ValueError(f"Invalid entry_source '{raw_es}' on transaction row {rec_idx + 1}.")
        raw_rs = rec.get("reconcile_status")
        reconcile_status_val = RECONCILE_STATUS_ACTIVE if (raw_rs is None or str(raw_rs).strip() == "") else str(raw_rs).strip().lower()
        if reconcile_status_val not in VALID_RECONCILE_STATUSES:
            raise ValueError(f"Invalid reconcile_status '{raw_rs}' on transaction row {rec_idx + 1}.")

        raw_ta = parse_merge_optional_int(rec.get("transfer_account_id"), f"{lbl}.transfer_account_id")
        eff_ta_for_draft = (
            (int(acct_id_map[raw_ta]) if (raw_ta is not None and raw_ta in acct_id_map) else None)
            if acct_id_map is not None
            else raw_ta
        )
        raw_ttx = parse_merge_optional_int(rec.get("transfer_tx_id"), f"{lbl}.transfer_tx_id")
        raw_sup = parse_merge_optional_int(rec.get("superseded_by_tx_id"), f"{lbl}.superseded_by_tx_id")
        raw_stmt_amt_in = parse_merge_finite_float(rec.get("raw_statement_amount"), f"{lbl}.raw_statement_amount", default=None, allow_none=True)
        if raw_stmt_amt_in is not None:
            raw_stmt_amt_in = round(float(raw_stmt_amt_in), 2)

        raw_cat_in = rec.get("category")
        if is_split_int == 1:
            cat_norm_val = "split" if (raw_cat_in is None or str(raw_cat_in).strip() == "") else str(raw_cat_in).strip().lower()
            if raw_ta is not None:
                raise ValueError(f"Split parent transaction id={lookup_tid} cannot carry transfer_account_id.")
        else:
            cat_norm_val = normalize_spending_or_system_category(raw_cat_in, "essential")

        canonical_splits: List[CanonicalSplitDraft] = []
        for norm_order, (_ord_k, _orig_i, sp_rec) in enumerate(sorted(splits_by_tid.get(lookup_tid, []), key=lambda item: (item[0], item[1]))):
            sp_cat_raw = str(sp_rec.get("category") or "").strip().lower()
            if sp_cat_raw == "split":
                raise ValueError("Split child line cannot have category 'split'.")
            sp_cat_norm = normalize_spending_or_system_category(sp_cat_raw, "essential")
            raw_sta = parse_merge_optional_int(sp_rec.get("transfer_account_id"), f"Transaction id={lookup_tid} split {norm_order + 1} transfer_account_id")
            if acct_id_map is not None and raw_sta is not None:
                if raw_sta not in acct_id_map:
                    raise ValueError(f"Merged transaction id={lookup_tid} split line {norm_order + 1} references unmapped transfer_account_id={raw_sta}.")
                mapped_sta: Optional[int] = int(acct_id_map[raw_sta])
            else:
                mapped_sta = raw_sta
            raw_sttx = parse_merge_optional_int(sp_rec.get("transfer_tx_id"), f"Transaction id={lookup_tid} split {norm_order + 1} transfer_tx_id")
            sp_id_opt = parse_merge_optional_int(sp_rec.get("id"), f"Transaction id={lookup_tid} split {norm_order + 1} id")
            canonical_splits.append(
                CanonicalSplitDraft(
                    split_id=sp_id_opt,
                    split_order=norm_order,
                    amount=sp_rec.get("amount"),
                    category=sp_cat_norm,
                    memo=str(sp_rec.get("memo") or ""),
                    transfer_account_id=mapped_sta,
                    transfer_tx_id=raw_sttx,
                )
            )

        canonical_drafts.append(
            CanonicalRegisterDraft(
                source_tx_id=lookup_tid,
                line_number=rec_idx + 1,
                account_id=mapped_aid,
                posted_date=p_date,
                tx_type=tx_type_val,
                payee=payee_val,
                amount=amt_val,
                category=cat_norm_val,
                ticker=sym_val,
                asset_class=str(rec.get("asset_class") or ASSET_CLASS_CASH),
                shares_delta=sh_val,
                price_per_share=price_val,
                fee=fee_val,
                cost_basis_delta=basis_val,
                transfer_account_id=eff_ta_for_draft,
                transfer_tx_id=raw_ttx,
                reconciled=bool(rec_flag_int),
                is_split=bool(is_split_int),
                splits=tuple(canonical_splits),
                entry_source=entry_source_val,
                reconcile_status=reconcile_status_val,
                superseded_by_tx_id=raw_sup,
                reconcile_bridge_window=str(rec.get("reconcile_bridge_window") or ""),
                memo=str(rec.get("memo") or ""),
                external_id=str(rec["external_id"]) if rec.get("external_id") is not None else None,
                raw_statement_fingerprint=str(rec.get("raw_statement_fingerprint") or "").strip(),
                raw_statement_amount=raw_stmt_amt_in,
                fingerprint=str(rec.get("fingerprint") or "").strip(),
                allow_negative_cost_basis_delta=(basis_val < 0.0),
                allow_zero_shares_basis_adjustment=(tx_type_val == TX_TYPE_SHARES_IN and abs(sh_val) == 0.0),
            )
        )

    for orphan_tid in sorted(splits_by_tid):
        if orphan_tid not in all_incoming_tx_ids:
            raise ValueError(f"Orphan transaction_splits row references missing transaction_id={orphan_tid}.")

    return CanonicalStatementBatch(source_format="ebenezer_backup_v1", rows=canonical_drafts, spot_prices=spot_prices), split_source_tids


def validate_backup_user_profile_row(
    rec: Dict[str, Any],
    filtered: Dict[str, Any],
) -> Dict[str, Any]:
    """Validates and normalizes a `user_profile` row during `ebenezer_backup_v1` restore."""
    if DecumulationKeys.USER_TIMEZONE in rec:
        if rec[DecumulationKeys.USER_TIMEZONE] is None:
            raise ValueError("user_timezone in user_profile cannot be null.")
        filtered[DecumulationKeys.USER_TIMEZONE] = validate_user_timezone(
            rec[DecumulationKeys.USER_TIMEZONE]
        )
    else:
        filtered[DecumulationKeys.USER_TIMEZONE] = DEFAULT_USER_TIMEZONE
    eff_tz_imp = str(filtered[DecumulationKeys.USER_TIMEZONE])
    curr_yr = user_today(eff_tz_imp).year
    filtered["market_poll_interval"] = normalize_backup_market_poll_interval(rec)
    filtered["intraday_poll_interval"] = (
        normalize_intraday_poll_interval(rec["intraday_poll_interval"], strict=True)
        if rec.get("intraday_poll_interval") is not None
        else DEFAULT_INTRADAY_POLL_INTERVAL
    )
    if DecumulationKeys.TREND_STRATEGY_OVERRIDES in rec and "trend_strategy_overrides_json" not in filtered:
        clean_ovr_b, _ = validate_and_merge_trend_strategies(
            rec[DecumulationKeys.TREND_STRATEGY_OVERRIDES], strict=True
        )
        filtered["trend_strategy_overrides_json"] = json.dumps(
            clean_ovr_b, separators=(",", ":")
        )
    elif "trend_strategy_overrides_json" in filtered and filtered["trend_strategy_overrides_json"] is not None:
        clean_ovr_b, _ = validate_and_merge_trend_strategies(
            filtered["trend_strategy_overrides_json"], strict=True
        )
        filtered["trend_strategy_overrides_json"] = json.dumps(
            clean_ovr_b, separators=(",", ":")
        )
    if "tracked_market_tickers" in filtered:
        raw_tt = filtered["tracked_market_tickers"]
        if raw_tt is None or not str(raw_tt).strip():
            filtered["tracked_market_tickers"] = DEFAULT_TRACKED_MARKET_TICKERS
        else:
            filtered["tracked_market_tickers"] = ", ".join(
                parse_tracked_market_tickers(raw_tt, strict=True)
            )
    if "defensive_sweep_ticker" in filtered:
        filtered["defensive_sweep_ticker"] = normalize_defensive_sweep_ticker(
            filtered["defensive_sweep_ticker"], strict=True
        )
    else:
        filtered["defensive_sweep_ticker"] = DEFAULT_DEFENSIVE_SWEEP_TICKER

    if DecumulationKeys.RETIREMENT_PLANNING_MODE in rec:
        filtered[DecumulationKeys.RETIREMENT_PLANNING_MODE] = normalize_retirement_planning_mode(
            rec.get(DecumulationKeys.RETIREMENT_PLANNING_MODE), strict=True
        )
    else:
        filtered[DecumulationKeys.RETIREMENT_PLANNING_MODE] = DEFAULT_RETIREMENT_PLANNING_MODE

    if filtered.get("birth_year") is not None:
        by1_imp = validate_birth_year_int(
            filtered["birth_year"], "birth_year", curr_yr
        )
    else:
        by1_imp = curr_yr - DEFAULT_PERSON_1_AGE
    filtered["birth_year"] = by1_imp

    if filtered.get("spouse_birth_year") is not None:
        by2_imp = validate_birth_year_int(
            filtered["spouse_birth_year"], "spouse_birth_year", curr_yr
        )
    else:
        by2_imp = curr_yr - DEFAULT_PERSON_2_AGE
    filtered["spouse_birth_year"] = by2_imp

    filtered = validate_and_normalize_user_profile_fields(filtered, ref_year=curr_yr)
    eff_fs_imp = normalize_filing_status(
        str(filtered.get(DecumulationKeys.FILING_STATUS) or "married_filing_jointly")
    )
    filtered["has_partner"] = (
        1
        if resolve_effective_has_partner(eff_fs_imp, filtered.get("has_partner", 1))
        else 0
    )
    validate_merged_profile_horizons(filtered, ref_year=curr_yr)
    filtered["profile_configured"] = 1
    age1_calc = max(18, min(120, curr_yr - int(filtered["birth_year"])))
    age2_calc = max(18, min(120, curr_yr - int(filtered["spouse_birth_year"])))
    if "last_seen_auto_stage" not in filtered or filtered["last_seen_auto_stage"] is None:
        try:
            det = detect_life_stage(
                age=age1_calc,
                retirement_age=int(filtered.get("retirement_age", DEFAULT_RETIREMENT_AGE_USER)),
                is_retired=bool(filtered.get("is_retired", 0)),
                has_partner=bool(filtered.get("has_partner", 1)),
                spouse_age=age2_calc,
                spouse_retirement_age=int(filtered.get("spouse_retirement_age", DEFAULT_RETIREMENT_AGE_USER)),
                spouse_is_retired=bool(filtered.get("spouse_is_retired", 0)),
                birth_year=int(filtered["birth_year"]),
                spouse_birth_year=int(filtered["spouse_birth_year"]),
                user_timezone=eff_tz_imp,
            )
            filtered["last_seen_auto_stage"] = det["auto_detected_stage"]
        except Exception:
            filtered["last_seen_auto_stage"] = 1
    return filtered


def _validate_backup_strict_json_object_str(
    raw_val: Any,
    context_label: str,
) -> str:
    if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
        return "{}"
    if isinstance(raw_val, dict):
        try:
            return json.dumps(raw_val, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{context_label} must contain finite JSON values: {exc}") from exc
    if isinstance(raw_val, str):
        try:
            parsed = parse_strict_json_str(raw_val)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"{context_label} has invalid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{context_label} must decode to a JSON object.")
        return json.dumps(parsed, allow_nan=False, separators=(",", ":"))
    raise ValueError(f"{context_label} must be a JSON string or object.")


def validate_backup_report_config_row(
    raw_row: Dict[str, Any],
    row_idx: int = 1,
    now_iso: Optional[str] = None,
) -> Dict[str, Any]:
    """Canonical `report_configs` row validator shared across `replace`, `replace_accounts`, and `merge`."""
    if not isinstance(raw_row, dict):
        raise ValueError(f"Row {row_idx} in 'report_configs' must be a JSON object.")
    lbl = f"report_configs[{row_idx}]"
    report_id = validate_report_id(raw_row.get("report_id"))
    is_hidden = validate_strict_backup_bool_int(
        raw_row.get("is_hidden", 0),
        f"{lbl}.is_hidden",
        default=0,
    )
    raw_mode = raw_row.get("default_display_mode")
    if raw_mode is None or (isinstance(raw_mode, str) and not raw_mode.strip()):
        display_mode = "table"
    else:
        display_mode = validate_report_display_mode(raw_mode)

    raw_chart = raw_row.get("default_chart_type")
    if raw_chart is None or (isinstance(raw_chart, str) and not raw_chart.strip()):
        chart_type = "grouped_bar"
    else:
        chart_type = validate_report_chart_type(raw_chart)

    saved_filters_json = _validate_backup_strict_json_object_str(
        raw_row.get("saved_filters_json"),
        f"{lbl}.saved_filters_json",
    )

    raw_so = raw_row.get("sort_order")
    if raw_so is None:
        sort_order = 100
    else:
        parsed_so = parse_merge_optional_int(raw_so, f"{lbl}.sort_order")
        if parsed_so is None or parsed_so < 0 or parsed_so > 10000:
            raise ValueError(f"{lbl}.sort_order must be between 0 and 10000.")
        sort_order = parsed_so

    raw_ver = raw_row.get("version")
    if raw_ver is None:
        version = 1
    else:
        parsed_ver = parse_merge_optional_int(raw_ver, f"{lbl}.version")
        if parsed_ver is None or parsed_ver < 1:
            raise ValueError(f"{lbl}.version must be >= 1.")
        version = parsed_ver

    raw_upd = raw_row.get("updated_at")
    if raw_upd is not None and isinstance(raw_upd, (bool, dict, list)):
        raise ValueError(f"{lbl}.updated_at must be a string.")
    updated_at = (
        str(raw_upd).strip()
        if (raw_upd is not None and str(raw_upd).strip())
        else (now_iso or utc_now_iso())
    )
    return {
        "report_id": report_id,
        "is_hidden": is_hidden,
        "default_display_mode": display_mode,
        "default_chart_type": chart_type,
        "saved_filters_json": saved_filters_json,
        "sort_order": sort_order,
        "version": version,
        "updated_at": updated_at,
    }


__all__ = [
    "BACKUP_COMPRESSED_SCHEMA_VERSION",
    "BACKUP_SCHEMA_MIGRATORS",
    "BACKUP_SCHEMA_VERSION",
    "BackupSchemaMigrator",
    "CURRENT_BACKUP_SCHEMA_REVISION",
    "build_backup_canonical_batch",
    "migrate_backup_dict",
    "normalize_backup_market_poll_interval",
    "normalize_backup_portfolios",
    "normalize_backup_spot_prices",
    "normalize_backup_tables_and_selective_accounts",
    "normalize_spending_or_system_category",
    "parse_merge_finite_float",
    "parse_merge_optional_int",
    "parse_strict_json_float",
    "parse_strict_json_str",
    "reject_non_finite_json_constant",
    "unwrap_compressed_backup_envelope",
    "validate_backup_account_row",
    "validate_backup_capex_row",
    "validate_backup_category_rule_row",
    "validate_backup_iso_date_field",
    "validate_backup_payee_rule_row",
    "validate_backup_portfolio_sleeves_table",
    "validate_backup_report_config_row",
    "validate_backup_saved_strategy_row",
    "validate_backup_user_profile_row",
    "validate_split_counterpart_links",
    "validate_strict_backup_bool_int",
]
