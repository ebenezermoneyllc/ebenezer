"""
Read-Only SimpleFIN Bridge Sync, SSRF/Credential Scrubbing & Token Exchange Engine.

Handles Base64 one-time setup token claiming (`exchange_simplefin_setup_token`),
HTTPS/DNS-validated account fetches (`fetch_simplefin_accounts`), multi-account preview
(`preview_simplefin_accounts`), credential disconnect (`disconnect_simplefin_credentials`),
and atomic single-transaction register sync (`sync_simplefin_transactions`).
All channels are strictly read-only and never execute writes to external financial institutions.
"""

import base64
from datetime import date, datetime, timedelta, timezone
import logging
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
from urllib.parse import urlsplit

import httpx

from ebenezer.canonical_import import CanonicalRegisterDraft, CanonicalStatementBatch
from ebenezer.config import INVESTMENT_ACCOUNT_TYPES
from ebenezer.db.accounts_and_portfolios import (
    list_accounts,
    parse_download_positions,
    record_account_download_metadata,
)
from ebenezer.db.categories_and_payees import (
    load_payee_rules_readonly,
    resolve_imported_payee_and_category,
)
from ebenezer.db.connection import (
    DB_WRITE_LOCK,
    bump_state_revision,
    get_active_user_timezone,
    get_db_connection,
    get_external_source_flags,
    is_mcp_readonly_mode,
    normalize_statement_date_str,
    utc_now_iso,
)
from ebenezer.db.statement_import_matching import import_statement_transaction
from ebenezer.finance.date_utils import NYSE_TZ, user_today
from ebenezer.logging_setup import install_credential_redacting_filters
from ebenezer.progress_tracker import ProgressThrottler, progress_scope
from ebenezer.secrets_store import (
    clear_simplefin_access_url,
    get_simplefin_access_url,
    has_simplefin_access_url,
    resolve_datafile_slug_for_db_path,
    scrub_url_credentials,
    set_simplefin_access_url,
    validate_simplefin_https_url,
)
from ebenezer.tx_type_inference import infer_cash_tx_type, infer_tx_type

logger = logging.getLogger(__name__)
SIMPLEFIN_DISABLED_ERROR: str = "SimpleFIN Bank Sync is disabled in Settings."
SIMPLEFIN_MAX_LOOKBACK_DAYS: int = 43
SIMPLEFIN_WATERMARK_OVERLAP_DAYS: int = 14

_CLAIM_PATH_TOKEN_RE = re.compile(r"(/claim/)([^\s'\"<>?#]+)", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9-]*(?:\s[^>]{0,200})?>|<!--[\s\S]{0,200}?-->")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]+")


class SimpleFINError(ValueError):
    """Raised when a SimpleFIN Bridge payload or credential input is malformed."""


__all__ = [
    "SIMPLEFIN_DISABLED_ERROR", "SIMPLEFIN_MAX_LOOKBACK_DAYS", "SIMPLEFIN_WATERMARK_OVERLAP_DAYS",
    "SimpleFINError", "disconnect_simplefin_credentials", "exchange_simplefin_setup_token",
    "fetch_simplefin_accounts", "preview_simplefin_accounts", "scrub_claim_url",
    "scrub_url_credentials", "sync_simplefin_transactions",
]


def scrub_claim_url(text: str, claim_url: str) -> str:
    """Scrubs SimpleFIN one-time `/claim/<token>` URLs and authority credentials from error strings."""
    clean = str(text or "")
    if claim_url:
        m = re.match(r"^(https?://[^/\s]+)", claim_url, re.IGNORECASE)
        redacted_claim = f"{m.group(1).lower()}/***" if m else "https://***"
        candidates = {claim_url}
        try:
            parsed = urlsplit(claim_url)
            scheme_l = (parsed.scheme or "").lower()
            netloc_l = (parsed.netloc or "").lower()
            if scheme_l and netloc_l:
                candidates.add(parsed._replace(scheme=scheme_l, netloc=netloc_l).geturl())
                if (scheme_l == "https" and parsed.port == 443) or (scheme_l == "http" and parsed.port == 80):
                    host_only = parsed.hostname or ""
                    if ":" in host_only and not host_only.startswith("["):
                        host_only = f"[{host_only}]"
                    auth = ""
                    if parsed.username is not None:
                        auth = f"{parsed.username}:{parsed.password}@" if parsed.password is not None else f"{parsed.username}@"
                    candidates.add(parsed._replace(scheme=scheme_l, netloc=f"{auth}{host_only.lower()}").geturl())
        except ValueError:
            pass
        for cand in sorted(candidates, key=len, reverse=True):
            if cand:
                clean = re.sub(re.escape(cand), redacted_claim, clean, flags=re.IGNORECASE)
    clean = _CLAIM_PATH_TOKEN_RE.sub(r"\1***", clean)
    return scrub_url_credentials(clean)


def _extract_simplefin_warnings(payload: Dict[str, Any]) -> List[str]:
    """Extracts, scrubs, strips HTML/control chars, bounds (`<= 240`), and deduplicates SimpleFIN notices."""
    raw_items: List[str] = []
    if isinstance(payload.get("errors"), list):
        for item in payload["errors"]:
            if isinstance(item, str) and item.strip():
                raw_items.append(item)
            elif isinstance(item, dict) and str(item.get("msg") or "").strip():
                raw_items.append(str(item["msg"]))
    if isinstance(payload.get("errlist"), list):
        for entry in payload["errlist"]:
            if isinstance(entry, dict):
                msg_s = str(entry.get("msg") or "").strip()
                code_s = str(entry.get("code") or "").strip()
                raw_items.append(f"[{code_s}] {msg_s}" if (code_s and msg_s and code_s not in msg_s) else (msg_s or code_s))

    seen: Set[str] = set()
    warnings: List[str] = []
    for raw_msg in raw_items:
        if not raw_msg:
            continue
        stripped = _CTRL_CHAR_RE.sub(" ", _HTML_TAG_RE.sub(" ", scrub_claim_url(raw_msg, "")))
        clean = " ".join(scrub_claim_url(stripped, "").split())
        if len(clean) > 240:
            clean = clean[:239].rstrip() + "…"
        if clean and clean not in seen:
            seen.add(clean)
            warnings.append(clean)
    return warnings


def _build_simplefin_conn_org_map(payload: Dict[str, Any]) -> Dict[str, str]:
    """Maps Protocol v2 `connections[].conn_id` to `org_name` / `name` / `org_url`."""
    conn_map: Dict[str, str] = {}
    if isinstance(payload.get("connections"), list):
        for c in payload["connections"]:
            if isinstance(c, dict):
                cid = str(c.get("conn_id") or "").strip()
                cname = str(c.get("org_name") or c.get("name") or c.get("org_url") or "").strip()
                if cid and cname:
                    conn_map[cid] = cname
    return conn_map


def _parse_valid_iso_ymd(raw_val: Any) -> Optional[date]:
    s = str(raw_val or "").strip()[:10]
    if len(s) != 10:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return None


def _resolve_simplefin_fetch_start_date(
    explicit_start_date: Optional[str],
    open_acct_rows: List[Any],
    *,
    account_id: Optional[int],
    account_mappings: Optional[Dict[str, int]],
    db_path: Optional[Union[str, Path]],
) -> str:
    """Resolves incremental `start-date` watermark (`[today - 43d, today]`) with 14-day settlement overlap."""
    if explicit_start_date is not None:
        return explicit_start_date
    today_dt = user_today(get_active_user_timezone(db_path=db_path))
    floor_dt = today_dt - timedelta(days=SIMPLEFIN_MAX_LOOKBACK_DAYS)
    if account_mappings is not None:
        pos_ids = {int(v) for v in account_mappings.values() if int(v or 0) > 0}
        targets = [r for r in open_acct_rows if int(r["id"]) in pos_ids]
    elif account_id is not None and int(account_id) > 0:
        aid = int(account_id)
        targets = [r for r in open_acct_rows if int(r["id"]) == aid]
    else:
        targets = [r for r in open_acct_rows if str(r["simplefin_account_id"] or "").strip()]
    if not targets:
        return floor_dt.isoformat()
    anchors: List[date] = []
    for r in targets:
        dl_dt = _parse_valid_iso_ymd(r["last_download_end"])
        rec_dt = _parse_valid_iso_ymd(r["last_reconciled_date"])
        if dl_dt is not None:
            anchors.append(max(floor_dt, min(today_dt, dl_dt - timedelta(days=SIMPLEFIN_WATERMARK_OVERLAP_DAYS))))
        elif rec_dt is not None:
            anchors.append(max(floor_dt, min(today_dt, rec_dt)))
        else:
            anchors.append(floor_dt)
    return max(floor_dt, min(today_dt, min(anchors))).isoformat()


def _extract_simplefin_holdings_and_cash_balance(
    sfin_acct: Dict[str, Any],
    sfin_bal: Optional[float],
    acct_type: str,
) -> Tuple[Optional[float], Optional[List[Dict[str, Any]]]]:
    """Separates implied cash (`balance - sum(holdings.market_value)`) and investment positions."""
    raw_holdings = sfin_acct.get("holdings")
    if not isinstance(raw_holdings, list) or len(raw_holdings) == 0:
        return sfin_bal, None
    holdings_mv_sum = 0.0
    all_mv_finite = True
    pos_candidates: List[Dict[str, Any]] = []
    for item in raw_holdings:
        if not isinstance(item, dict):
            all_mv_finite = False
            continue
        sym = str(item.get("symbol") or item.get("ticker") or "").strip().upper()
        if sym == "CASH":
            continue
        raw_mv = item.get("market_value") if item.get("market_value") is not None else item.get("market-value")
        mv_ok = False
        if raw_mv is not None and not isinstance(raw_mv, bool) and not (isinstance(raw_mv, str) and not raw_mv.strip()):
            try:
                mv_f = float(raw_mv)
                if math.isfinite(mv_f):
                    holdings_mv_sum += mv_f
                    mv_ok = True
            except (TypeError, ValueError, OverflowError):
                pass
        if not mv_ok:
            all_mv_finite = False
        raw_sh = item.get("shares")
        if sym and raw_sh is not None and not isinstance(raw_sh, bool):
            try:
                sh_f = float(raw_sh)
                if math.isfinite(sh_f) and sh_f >= 0.0:
                    pos_candidates.append({"ticker": sym, "shares": sh_f})
            except (TypeError, ValueError, OverflowError):
                pass
    cash_bal = round(float(sfin_bal) - holdings_mv_sum, 2) if (sfin_bal is not None and all_mv_finite) else None
    parsed_pos = parse_download_positions(pos_candidates, strict=False)
    dl_positions = parsed_pos if (acct_type in INVESTMENT_ACCOUNT_TYPES and parsed_pos) else None
    return cash_bal, dl_positions


def exchange_simplefin_setup_token(
    setup_token: str,
    db_path: Optional[Union[str, Path]] = None,
    *,
    external_source_flags_fn: Optional[Callable[..., Dict[str, bool]]] = None,
) -> str:
    """Decodes a Base64 SimpleFIN Setup Token into its claim URL and exchanges it via POST."""
    flags_fn = external_source_flags_fn or get_external_source_flags
    if not flags_fn(db_path=db_path)["enable_simplefin"]:
        logger.info("SimpleFIN token exchange rejected because SimpleFIN Bank Sync is disabled in Settings.")
        raise ValueError(SIMPLEFIN_DISABLED_ERROR)

    try:
        claim_url = base64.b64decode(str(setup_token or "").strip(), validate=True).decode("utf-8").strip()
    except Exception:
        raise ValueError("Invalid Base64 SimpleFIN setup token.") from None
    try:
        claim_url = validate_simplefin_https_url(claim_url, resolve_dns=True)
    except ValueError as exc:
        raise ValueError(scrub_claim_url(str(exc), claim_url)) from None
    install_credential_redacting_filters()
    try:
        with httpx.Client(timeout=15.0, follow_redirects=False) as client:
            resp = client.post(claim_url)
            if 300 <= int(getattr(resp, "status_code", 200) or 0) < 400 or getattr(resp, "is_redirect", False):
                raise ValueError("SimpleFIN HTTP redirects are not permitted.")
            resp.raise_for_status()
            exchanged_url = resp.text.strip()
    except httpx.HTTPError as exc:
        raise ValueError(f"SimpleFIN request failed: {scrub_claim_url(str(exc), claim_url)}") from None
    try:
        return validate_simplefin_https_url(exchanged_url, resolve_dns=True)
    except ValueError as exc:
        raise ValueError(scrub_url_credentials(str(exc))) from None


def fetch_simplefin_accounts(
    resolved_url: str,
    *,
    start_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Executes an HTTPS-validated, redirect-blocked read-only GET against `<access_url>/accounts`."""
    try:
        validated_url = validate_simplefin_https_url(resolved_url, resolve_dns=True)
    except ValueError as exc:
        raise ValueError(scrub_url_credentials(str(exc))) from None

    accounts_endpoint = validated_url.rstrip("/") + "/accounts"
    params: Dict[str, Any] = {}
    if start_date is not None:
        dt_epoch = int(datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
        params["start-date"] = str(dt_epoch)

    install_credential_redacting_filters()
    try:
        with httpx.Client(timeout=20.0, follow_redirects=False) as client:
            resp = client.get(accounts_endpoint, params=params) if params else client.get(accounts_endpoint)
            if 300 <= int(getattr(resp, "status_code", 200) or 0) < 400 or getattr(resp, "is_redirect", False):
                raise ValueError("SimpleFIN HTTP redirects are not permitted.")
            resp.raise_for_status()
            try:
                parsed = resp.json()
            except ValueError:
                raise SimpleFINError("SimpleFIN Bridge returned an unreadable non-JSON response.") from None
            if not isinstance(parsed, dict):
                raise SimpleFINError("SimpleFIN response payload must be a JSON object.")
            return parsed
    except httpx.HTTPError as exc:
        raise ValueError(f"SimpleFIN request failed: {scrub_url_credentials(str(exc))}") from None


def _parse_optional_simplefin_balance(raw_bal: Any) -> Optional[float]:
    if raw_bal is None or (isinstance(raw_bal, str) and not raw_bal.strip()):
        return None
    if isinstance(raw_bal, bool):
        raise SimpleFINError("SimpleFIN account 'balance' must be a number or numeric string, not boolean.")
    try:
        val = float(raw_bal)
    except (ValueError, TypeError, OverflowError) as exc:
        raise SimpleFINError(f"SimpleFIN account has invalid 'balance' field {raw_bal!r}.") from exc
    if not math.isfinite(val):
        raise SimpleFINError("SimpleFIN account has non-finite 'balance' field.")
    return round(val, 2)


def _unix_ts_to_iso_date(raw_num: Any, *, allow_zero_none: bool, use_nyse_tz: bool = False) -> Optional[str]:
    try:
        ts_f = float(raw_num)
    except (ValueError, TypeError, OverflowError) as exc:
        raise SimpleFINError(f"Invalid SimpleFIN Unix timestamp {raw_num!r}.") from exc
    if not math.isfinite(ts_f):
        raise SimpleFINError("SimpleFIN timestamp must be finite.")
    if ts_f <= 0:
        if allow_zero_none:
            return None
        raise SimpleFINError(f"SimpleFIN timestamp ({raw_num!r}) must be positive.")
    try:
        dt = datetime.fromtimestamp(ts_f, tz=NYSE_TZ if use_nyse_tz else timezone.utc)
    except (ValueError, TypeError, OverflowError, OSError) as exc:
        raise SimpleFINError(f"Out-of-range SimpleFIN Unix timestamp {raw_num!r}.") from exc
    if not (1900 <= dt.year <= 2200):
        raise SimpleFINError(f"Out-of-range SimpleFIN date year ({dt.year}).")
    return dt.strftime("%Y-%m-%d")


def _parse_optional_simplefin_timestamp(raw_ts: Any) -> Optional[str]:
    if raw_ts is None:
        return None
    if isinstance(raw_ts, bool):
        raise SimpleFINError("SimpleFIN timestamp cannot be a boolean.")
    if isinstance(raw_ts, (int, float)):
        return _unix_ts_to_iso_date(raw_ts, allow_zero_none=True, use_nyse_tz=True)
    if isinstance(raw_ts, str):
        clean = raw_ts.strip()
        if not clean:
            return None
        if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", clean):
            return _unix_ts_to_iso_date(clean, allow_zero_none=True, use_nyse_tz=True)
        try:
            return normalize_statement_date_str(clean)
        except ValueError as exc:
            raise SimpleFINError(str(exc)) from exc
    raise SimpleFINError(f"Invalid SimpleFIN timestamp {raw_ts!r}.")


def _resolve_and_save_simplefin_url(
    *,
    access_url: Optional[str] = None,
    setup_token: Optional[str] = None,
    slug: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
    resolve_dns: bool = False,
    exchange_token_fn: Optional[Callable[..., str]] = None,
    external_source_flags_fn: Optional[Callable[..., Dict[str, bool]]] = None,
) -> Tuple[str, str]:
    eff_slug = slug or resolve_datafile_slug_for_db_path(db_path=db_path)
    clean_access = str(access_url or "").strip()
    clean_token = str(setup_token or "").strip()
    if clean_access:
        try:
            clean_access = validate_simplefin_https_url(clean_access, resolve_dns=resolve_dns)
        except ValueError as exc:
            raise ValueError(scrub_url_credentials(str(exc))) from None
        set_simplefin_access_url(eff_slug, clean_access)
        return eff_slug, clean_access
    if clean_token:
        if clean_token.lower().startswith(("https://", "http://")):
            try:
                resolved = validate_simplefin_https_url(clean_token, resolve_dns=resolve_dns)
            except ValueError as exc:
                raise ValueError(scrub_url_credentials(str(exc))) from None
        else:
            if exchange_token_fn is not None:
                resolved = exchange_token_fn(clean_token, db_path=db_path)
            else:
                resolved = exchange_simplefin_setup_token(
                    clean_token, db_path=db_path, external_source_flags_fn=external_source_flags_fn
                )
            try:
                resolved = validate_simplefin_https_url(resolved, resolve_dns=resolve_dns)
            except ValueError as exc:
                raise ValueError(scrub_url_credentials(str(exc))) from None
        set_simplefin_access_url(eff_slug, resolved)
        return eff_slug, resolved
    return eff_slug, get_simplefin_access_url(eff_slug)


def preview_simplefin_accounts(
    setup_token: Optional[str] = None,
    slug: Optional[str] = None,
    mock_payload: Optional[Dict[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
    *,
    exchange_token_fn: Optional[Callable[..., str]] = None,
    external_source_flags_fn: Optional[Callable[..., Dict[str, bool]]] = None,
) -> Dict[str, Any]:
    """
    Exchanges a one-time SimpleFIN Setup Token (if provided), immediately persists the
    resulting Access URL in `<data_dir>/secrets.json` so the setup token is never burned,
    and returns discovered SimpleFIN accounts with existing `simplefin_account_id` matches.
    """
    flags_fn = external_source_flags_fn or get_external_source_flags
    if not flags_fn(db_path=db_path)["enable_simplefin"]:
        logger.info("SimpleFIN preview rejected because SimpleFIN Bank Sync is disabled in Settings.")
        raise ValueError(SIMPLEFIN_DISABLED_ERROR)

    eff_slug, resolved_url = _resolve_and_save_simplefin_url(
        setup_token=setup_token, slug=slug, db_path=db_path, resolve_dns=(mock_payload is None),
        exchange_token_fn=exchange_token_fn, external_source_flags_fn=external_source_flags_fn,
    )
    if mock_payload is not None:
        payload = mock_payload
    else:
        if not resolved_url:
            raise ValueError("Enter a SimpleFIN Setup Token or Access URL to preview accounts.")
        default_preview_start = (
            user_today(get_active_user_timezone(db_path=db_path)) - timedelta(days=SIMPLEFIN_MAX_LOOKBACK_DAYS)
        ).isoformat()
        payload = fetch_simplefin_accounts(resolved_url, start_date=default_preview_start)

    matched_by_sfin_id: Dict[str, int] = {}
    for a in list_accounts(db_path=db_path):
        if not bool(a.get("is_closed", False)):
            sf_id = str(a.get("simplefin_account_id") or "").strip()
            if sf_id:
                matched_by_sfin_id[sf_id] = int(a["id"])

    if not isinstance(payload, dict):
        raise SimpleFINError("SimpleFIN response payload must be a JSON object.")
    warnings = _extract_simplefin_warnings(payload)
    conn_name_by_id = _build_simplefin_conn_org_map(payload)
    raw_accts = payload.get("accounts")
    if raw_accts is None:
        raw_accts = []
    elif not isinstance(raw_accts, list):
        raise SimpleFINError("Invalid SimpleFIN accounts list.")

    discovered: List[Dict[str, Any]] = []
    for idx, sfin_acct in enumerate(raw_accts):
        if not isinstance(sfin_acct, dict):
            continue
        sfin_id = str(sfin_acct.get("id") or f"sfin_{idx + 1}").strip()
        name = str(sfin_acct.get("name") or sfin_id).strip()
        org_obj = sfin_acct.get("org") if isinstance(sfin_acct.get("org"), dict) else {}
        org_name = (
            str(org_obj.get("name") or org_obj.get("domain") or "").strip()
            or conn_name_by_id.get(str(sfin_acct.get("conn_id") or "").strip(), "")
        )
        currency = str(sfin_acct.get("currency") or "USD").strip().upper()
        bal = _parse_optional_simplefin_balance(sfin_acct.get("balance"))
        raw_bdate = sfin_acct.get("balance-date") if sfin_acct.get("balance-date") is not None else sfin_acct.get("balance_date")
        bal_date = _parse_optional_simplefin_timestamp(raw_bdate)
        tx_list = sfin_acct.get("transactions")
        discovered.append({
            "sfin_id": sfin_id, "name": name, "org_name": org_name, "currency": currency,
            "balance": bal, "balance_date": bal_date,
            "tx_count": len(tx_list) if isinstance(tx_list, list) else 0,
            "matched_account_id": matched_by_sfin_id.get(sfin_id),
        })

    return {
        "accounts": discovered,
        "warnings": warnings,
        "has_simplefin_credentials": has_simplefin_access_url(eff_slug),
    }


def disconnect_simplefin_credentials(
    slug: Optional[str] = None,
    clear_account_mappings: bool = False,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Removes saved SimpleFIN credentials from `<data_dir>/secrets.json` for the active datafile."""
    eff_slug = slug or resolve_datafile_slug_for_db_path(db_path=db_path)
    with DB_WRITE_LOCK:
        had_creds = has_simplefin_access_url(eff_slug)
        cleared_mappings = 0
        bumped_in_tx = False
        if clear_account_mappings or had_creds:
            now = utc_now_iso()
            with get_db_connection(db_path=db_path, write=True) as conn:
                if clear_account_mappings:
                    cur = conn.execute(
                        "UPDATE accounts SET simplefin_account_id = NULL, version = version + 1, updated_at = ? "
                        "WHERE simplefin_account_id IS NOT NULL AND TRIM(simplefin_account_id) != ''",
                        (now,),
                    )
                    cleared_mappings = int(cur.rowcount or 0)
                if had_creds or cleared_mappings > 0:
                    bump_state_revision("disconnect_simplefin", conn=conn)
                    bumped_in_tx = True
        removed = clear_simplefin_access_url(eff_slug)
        if removed and not bumped_in_tx:
            bump_state_revision("disconnect_simplefin", db_path=db_path)
        return {
            "cleared": bool(removed or cleared_mappings > 0),
            "has_simplefin_credentials": has_simplefin_access_url(eff_slug),
            "cleared_mappings": cleared_mappings,
        }


def sync_simplefin_transactions(
    account_id: Optional[int] = None,
    access_url: Optional[str] = None,
    setup_token: Optional[str] = None,
    mock_payload: Optional[Dict[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
    *,
    account_mappings: Optional[Dict[str, int]] = None,
    start_date: Optional[str] = None,
    slug: Optional[str] = None,
    exchange_token_fn: Optional[Callable[..., str]] = None,
    external_source_flags_fn: Optional[Callable[..., Dict[str, bool]]] = None,
) -> Dict[str, Any]:
    """
    Pulls read-only account transactions from SimpleFIN Bridge (or evaluates `mock_payload`),
    routes multi-account batches, deduplicates into `transactions`, records watermarks, and links transfers.
    """
    with progress_scope("simplefin_sync", "Downloading SimpleFIN statement entries…"):
        return _sync_simplefin_transactions_impl(
            account_id=account_id, access_url=access_url, setup_token=setup_token,
            mock_payload=mock_payload, db_path=db_path, account_mappings=account_mappings,
            start_date=start_date, slug=slug, exchange_token_fn=exchange_token_fn,
            external_source_flags_fn=external_source_flags_fn,
        )


def _sync_simplefin_transactions_impl(
    account_id: Optional[int] = None,
    access_url: Optional[str] = None,
    setup_token: Optional[str] = None,
    mock_payload: Optional[Dict[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
    *,
    account_mappings: Optional[Dict[str, int]] = None,
    start_date: Optional[str] = None,
    slug: Optional[str] = None,
    exchange_token_fn: Optional[Callable[..., str]] = None,
    external_source_flags_fn: Optional[Callable[..., Dict[str, bool]]] = None,
) -> Dict[str, Any]:
    flags_fn = external_source_flags_fn or get_external_source_flags
    if not flags_fn(db_path=db_path)["enable_simplefin"]:
        logger.info("SimpleFIN sync rejected because SimpleFIN Bank Sync is disabled in Settings.")
        raise ValueError(SIMPLEFIN_DISABLED_ERROR)

    explicit_start_date = (
        normalize_statement_date_str(start_date)
        if (start_date is not None and str(start_date).strip() != "")
        else None
    )
    eff_slug, resolved_url = _resolve_and_save_simplefin_url(
        access_url=access_url, setup_token=setup_token, slug=slug, db_path=db_path,
        resolve_dns=(mock_payload is None), exchange_token_fn=exchange_token_fn,
        external_source_flags_fn=external_source_flags_fn,
    )
    if mock_payload is None and not resolved_url:
        raise ValueError(
            "Either access_url, setup_token, saved SimpleFIN credentials, or mock_payload is required for SimpleFIN sync."
        )

    with get_db_connection(db_path=db_path, write=False) as rconn:
        acct_rows = rconn.execute(
            "SELECT id, COALESCE(is_closed, 0) AS is_closed, account_type, "
            "simplefin_account_id, last_download_end, last_reconciled_date FROM accounts"
        ).fetchall()
    open_acct_rows = [r for r in acct_rows if not bool(r["is_closed"])]

    if mock_payload is not None:
        payload = mock_payload
    else:
        fetch_start_date = _resolve_simplefin_fetch_start_date(
            explicit_start_date, open_acct_rows, account_id=account_id,
            account_mappings=account_mappings, db_path=db_path,
        )
        payload = fetch_simplefin_accounts(resolved_url, start_date=fetch_start_date)

    if account_mappings is not None:
        positive_targets = {int(v) for v in account_mappings.values() if int(v or 0) > 0}
        if not positive_targets and (account_id is None or int(account_id) <= 0):
            raise ValueError("Select at least one Ebenezer Money account mapping before syncing SimpleFIN.")

    closed_by_acct_id = {int(r["id"]): bool(r["is_closed"]) for r in acct_rows}
    acct_type_by_id = {int(r["id"]): str(r["account_type"] or "").strip().lower() for r in acct_rows}
    if account_mappings is not None:
        for sfin_key, target_aid_raw in account_mappings.items():
            if not str(sfin_key or "").strip():
                continue
            target_aid_chk = int(target_aid_raw or 0)
            if target_aid_chk > 0:
                if target_aid_chk not in closed_by_acct_id:
                    raise ValueError(f"Target account id={target_aid_chk} not found.")
                if closed_by_acct_id[target_aid_chk]:
                    raise ValueError(f"Target account id={target_aid_chk} is closed and cannot receive SimpleFIN imports.")
    if account_id is not None and int(account_id) > 0:
        aid_int = int(account_id)
        if aid_int not in closed_by_acct_id:
            raise ValueError(f"Account id={aid_int} not found.")
        if closed_by_acct_id[aid_int]:
            raise ValueError(f"Target account id={aid_int} is closed and cannot receive SimpleFIN imports.")
    mapped_open_by_sfin: Dict[str, int] = {
        str(r["simplefin_account_id"]).strip(): int(r["id"])
        for r in open_acct_rows
        if r["simplefin_account_id"] is not None and str(r["simplefin_account_id"]).strip()
    }

    sfin_payee_rules = load_payee_rules_readonly(db_path=db_path)
    if not isinstance(payload, dict):
        raise SimpleFINError("SimpleFIN response payload must be a JSON object.")
    warnings = _extract_simplefin_warnings(payload)
    raw_sfin_accounts = payload.get("accounts")
    if raw_sfin_accounts is None:
        raw_sfin_accounts = []
    elif not isinstance(raw_sfin_accounts, list):
        raise SimpleFINError("Invalid SimpleFIN accounts list.")
    prepared_accounts: List[Dict[str, Any]] = []
    autobind_pair: Optional[Tuple[str, int]] = None

    for idx, sfin_acct in enumerate(raw_sfin_accounts):
        if not isinstance(sfin_acct, dict):
            raise SimpleFINError(f"SimpleFIN account entry {idx + 1} must be a JSON object.")
        sfin_id = str(sfin_acct.get("id") or "").strip()
        lookup_key = sfin_id or f"sfin_{idx + 1}"

        target_aid = 0
        if account_mappings is not None:
            target_aid = int(account_mappings.get(lookup_key, account_mappings.get(sfin_id, 0)) or 0)
        elif account_id is not None and int(account_id) > 0:
            target_aid = int(account_id)
            if len(raw_sfin_accounts) == 1 and sfin_id and sfin_id not in mapped_open_by_sfin:
                autobind_pair = (sfin_id, target_aid)
        elif sfin_id and sfin_id in mapped_open_by_sfin:
            target_aid = mapped_open_by_sfin[sfin_id]
        if target_aid <= 0:
            continue

        acct_seen_dates: List[str] = []
        prepared_drafts: List[CanonicalRegisterDraft] = []
        raw_txs = sfin_acct.get("transactions")
        if raw_txs is None:
            raw_txs = []
        elif not isinstance(raw_txs, list):
            raise SimpleFINError("Invalid SimpleFIN transactions list.")
        for tx in raw_txs:
            if not isinstance(tx, dict):
                raise SimpleFINError("Invalid SimpleFIN transaction entry.")
            raw_posted = tx.get("posted")
            if raw_posted is None or (isinstance(raw_posted, str) and not raw_posted.strip()):
                raw_posted = tx.get("transacted_at")
            if isinstance(raw_posted, bool) or raw_posted is None:
                raise SimpleFINError("SimpleFIN transaction is missing required 'posted' or 'transacted_at' timestamp.")
            if isinstance(raw_posted, (int, float)):
                posted_date = str(_unix_ts_to_iso_date(raw_posted, allow_zero_none=False))
            elif isinstance(raw_posted, str) and raw_posted.strip():
                clean_p = raw_posted.strip()
                if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", clean_p):
                    posted_date = str(_unix_ts_to_iso_date(clean_p, allow_zero_none=False))
                else:
                    try:
                        posted_date = normalize_statement_date_str(clean_p)
                    except ValueError as exc:
                        raise SimpleFINError(str(exc)) from exc
            else:
                raise SimpleFINError("SimpleFIN transaction has invalid 'posted' or 'transacted_at' timestamp.")

            if explicit_start_date is not None and posted_date < explicit_start_date:
                continue
            acct_seen_dates.append(posted_date)

            raw_amount = tx.get("amount")
            if raw_amount is None or isinstance(raw_amount, bool) or (isinstance(raw_amount, str) and not raw_amount.strip()):
                raise SimpleFINError("SimpleFIN transaction is missing required 'amount' field.")
            try:
                amount = float(raw_amount)
            except (ValueError, TypeError, OverflowError) as exc:
                raise SimpleFINError(f"SimpleFIN transaction has invalid 'amount' {raw_amount!r}.") from exc
            if not math.isfinite(amount):
                raise SimpleFINError("SimpleFIN transaction has non-finite 'amount' field.")
            raw_payee = str(tx.get("description") or tx.get("payee") or "SimpleFIN Entry").strip()
            memo = str(tx.get("memo") or "").strip()
            ext_id = str(tx.get("id") or "") or None
            payee, category = resolve_imported_payee_and_category(
                raw_payee, amount, tx.get("category"), rules=sfin_payee_rules
            )
            sfin_tx_type = infer_tx_type(amount=amount, category=category, demote_unlinked_transfer=True)
            try:
                draft = CanonicalRegisterDraft(
                    posted_date=posted_date, tx_type=sfin_tx_type, payee=payee,
                    raw_statement_payee=raw_payee, amount=amount, category=category,
                    memo=memo, external_id=ext_id, account_id=target_aid,
                )
            except ValueError as exc:
                raise SimpleFINError(str(exc)) from exc
            prepared_drafts.append(draft)

        acct_batch = CanonicalStatementBatch(source_format="simplefin", rows=prepared_drafts)
        sfin_bal = _parse_optional_simplefin_balance(sfin_acct.get("balance"))
        eff_cash_bal, dl_positions = _extract_simplefin_holdings_and_cash_balance(
            sfin_acct, sfin_bal, acct_type_by_id.get(target_aid, "")
        )
        raw_bdate = sfin_acct.get("balance-date") if sfin_acct.get("balance-date") is not None else sfin_acct.get("balance_date")
        sfin_bal_date = _parse_optional_simplefin_timestamp(raw_bdate)
        dl_start = min(acct_seen_dates) if acct_seen_dates else sfin_bal_date
        dl_end = max(acct_seen_dates) if acct_seen_dates else sfin_bal_date
        prepared_accounts.append({
            "target_aid": target_aid, "batch": acct_batch, "dl_start": dl_start, "dl_end": dl_end,
            "cash_bal": eff_cash_bal, "dl_positions": dl_positions, "sfin_bal_date": sfin_bal_date,
        })

    did_mutate = False
    imported_count = 0
    deduplicated_count = 0
    matched_transfers = 0
    imported_ids: List[int] = []
    synced_account_ids: List[int] = []
    claimed_mirror_ids: Set[int] = set()
    claimed_unlinked_ids: Set[int] = set()

    with get_db_connection(db_path=db_path, write=True) as conn:
        status_by_id = {
            int(r["id"]): bool(r["is_closed"])
            for r in conn.execute("SELECT id, COALESCE(is_closed, 0) AS is_closed FROM accounts").fetchall()
        }
        now_iso = utc_now_iso()
        if account_mappings is not None:
            for sfin_key, target_aid_raw in account_mappings.items():
                if not str(sfin_key or "").strip():
                    continue
                target_aid = int(target_aid_raw or 0)
                if target_aid > 0:
                    if target_aid not in status_by_id:
                        raise ValueError(f"Target account id={target_aid} not found.")
                    if status_by_id[target_aid]:
                        raise ValueError(f"Target account id={target_aid} is closed and cannot receive SimpleFIN imports.")
            for sfin_key, target_aid_raw in account_mappings.items():
                clean_sf_key = str(sfin_key or "").strip()
                if not clean_sf_key:
                    continue
                target_aid = int(target_aid_raw or 0)
                prev_rows = conn.execute(
                    "SELECT id FROM accounts WHERE simplefin_account_id = ? AND id != ?",
                    (clean_sf_key, target_aid),
                ).fetchall()
                for pr in prev_rows:
                    conn.execute(
                        "UPDATE accounts SET simplefin_account_id = NULL, version = version + 1, updated_at = ? WHERE id = ?",
                        (now_iso, int(pr["id"])),
                    )
                    did_mutate = True
                if target_aid > 0:
                    cur_sf = conn.execute("SELECT simplefin_account_id FROM accounts WHERE id = ?", (target_aid,)).fetchone()
                    if cur_sf and str(cur_sf["simplefin_account_id"] or "").strip() != clean_sf_key:
                        conn.execute(
                            "UPDATE accounts SET simplefin_account_id = ?, version = version + 1, updated_at = ? WHERE id = ?",
                            (clean_sf_key, now_iso, target_aid),
                        )
                        did_mutate = True

        if account_id is not None and int(account_id) > 0:
            aid_int = int(account_id)
            if aid_int not in status_by_id:
                raise ValueError(f"Account id={aid_int} not found.")
            if status_by_id[aid_int]:
                raise ValueError(f"Target account id={aid_int} is closed and cannot receive SimpleFIN imports.")

        if autobind_pair is not None:
            bind_sfin_id, bind_aid = autobind_pair
            cur_bind = conn.execute(
                "UPDATE accounts SET simplefin_account_id = ?, version = version + 1, updated_at = ? "
                "WHERE id = ? AND (simplefin_account_id IS NULL OR TRIM(simplefin_account_id) = '')",
                (bind_sfin_id, now_iso, bind_aid),
            )
            if cur_bind.rowcount:
                did_mutate = True

        combined_sfin_batch = CanonicalStatementBatch(
            source_format="simplefin",
            rows=[draft for prep in prepared_accounts for draft in prep["batch"].rows],
        )
        total_sfin_txs = len(combined_sfin_batch.rows)
        sfin_throttler = ProgressThrottler(every_n=250)
        sfin_row_ord = 0
        seen_batch_keys: Dict[Tuple[Any, ...], int] = {}
        for prep in prepared_accounts:
            target_aid = int(prep["target_aid"])
            if target_aid not in status_by_id:
                raise ValueError(f"Target account id={target_aid} not found.")
            if status_by_id[target_aid]:
                raise ValueError(f"Target account id={target_aid} is closed and cannot receive SimpleFIN imports.")
            if target_aid not in synced_account_ids:
                synced_account_ids.append(target_aid)

            for draft in prep["batch"].rows:
                sfin_row_ord += 1
                sfin_throttler.tick(
                    sfin_row_ord, total_sfin_txs,
                    lambda c, t: f"Importing SimpleFIN entries ({c:,} of {t:,} rows)…",
                    phase="simplefin_sync",
                )
                eff_sf_type = infer_cash_tx_type(draft.amount)
                b_key = (
                    int(target_aid), draft.posted_date, eff_sf_type, draft.amount, "", 0.0,
                    " ".join((draft.raw_statement_payee or draft.payee).strip().lower().split()),
                    str(draft.external_id or "").strip().lower(),
                )
                batch_occ = seen_batch_keys.get(b_key, 0)
                seen_batch_keys[b_key] = batch_occ + 1

                res = import_statement_transaction(
                    account_id=target_aid, posted_date=draft.posted_date, tx_type=draft.tx_type,
                    payee=draft.payee, raw_statement_payee=draft.raw_statement_payee,
                    amount=draft.amount, category=draft.category, memo=draft.memo,
                    external_id=draft.external_id, claimed_mirror_ids=claimed_mirror_ids,
                    claimed_unlinked_ids=claimed_unlinked_ids, bump_revision=False,
                    batch_occurrence_index=batch_occ, db_path=db_path, conn=conn,
                    skip_market_seed=True,
                )
                if res.get("deduplicated"):
                    deduplicated_count += 1
                    if res.get("upgraded_user_entry"):
                        did_mutate = True
                elif res.get("matched_mirror_only"):
                    matched_transfers += 1
                    did_mutate = True
                else:
                    imported_count += 1
                    imported_ids.append(int(res["id"]))
                    did_mutate = True
                    if res.get("matched_transfer"):
                        matched_transfers += 1

            dl_start, dl_end = prep["dl_start"], prep["dl_end"]
            cash_bal, dl_positions, sfin_bal_date = prep["cash_bal"], prep["dl_positions"], prep["sfin_bal_date"]
            if dl_start or dl_end or cash_bal is not None or dl_positions is not None:
                if record_account_download_metadata(
                    account_id=target_aid, download_start=dl_start, download_end=dl_end,
                    ledger_balance=cash_bal, ledger_as_of=sfin_bal_date or dl_end,
                    clear_ledger_balance_when_none=(cash_bal is None), download_positions=dl_positions,
                    clear_positions_when_none=False, bump_revision=False, db_path=db_path, conn=conn,
                ):
                    did_mutate = True

        if not is_mcp_readonly_mode():
            lock_cur = conn.execute(
                "UPDATE system_state SET created_via_mcp = 0 WHERE id = 1 AND COALESCE(created_via_mcp, 0) != 0"
            )
            if lock_cur.rowcount:
                did_mutate = True

        if did_mutate:
            bump_state_revision("sync_simplefin_batch", db_path=db_path, conn=conn)

    return {
        "source": "simplefin",
        "account_id": account_id if account_id is not None else (synced_account_ids[0] if len(synced_account_ids) == 1 else None),
        "synced_account_ids": synced_account_ids,
        "imported_count": imported_count,
        "deduplicated_count": deduplicated_count,
        "matched_transfers": matched_transfers,
        "imported_ids": imported_ids,
        "warnings": warnings,
        "has_simplefin_credentials": has_simplefin_access_url(eff_slug),
    }
