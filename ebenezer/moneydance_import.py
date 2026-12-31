"""
JSON Archive Auto-Detection & Unified Register Converter for Ebenezer Money.

Converts Moneydance `.json` exports (`all_items` containing `curr`, `csnap`, `csplit`,
`acct`, and double-entry `txn` split records) into Ebenezer Money's lossless
`ebenezer_backup_v1` dictionary (`accounts` + `transactions` + `transaction_splits` + `spot_prices`).

Preserves penny-exact account cash balances across bank, credit card, investment, loan,
and asset accounts, links transfers between active accounts as paired mirror entries,
and replays chronological stock splits (`csplit`) onto active security holdings.
"""

from datetime import datetime, timezone
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ebenezer.canonical_import import (
    CanonicalRegisterDraft,
    CanonicalSplitDraft,
    CanonicalStatementBatch,
)
from ebenezer.config import (
    ACCOUNT_OWNER_JOINT,
    ACCOUNT_OWNER_PERSON_1,
    ACCOUNT_TYPE_CASH,
    ACCOUNT_TYPE_CHECKING,
    ACCOUNT_TYPE_CREDIT_CARD,
    ACCOUNT_TYPE_LOAN,
    ACCOUNT_TYPE_SAVINGS,
    ASSET_CLASS_BOND,
    ASSET_CLASS_CASH,
    BOND_TICKERS,
    CASH_TICKERS,
    INDIVIDUAL_ONLY_ACCOUNT_TYPES,
    INVESTMENT_ACCOUNT_TYPES,
    LEGACY_IMPORT_CATEGORY_ALIASES,
    PRIMARY_PORTFOLIO_ID,
    PRIMARY_PORTFOLIO_NAME,
    TX_TYPE_BALANCE_ADJUSTMENT,
    TX_TYPE_OPENING_CASH,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_STOCK_SPLIT,
    TX_TYPE_TRANSFER,
    VALID_ACCOUNT_OWNERS,
    VALID_ACCOUNT_TYPES,
)
from ebenezer.db.accounts_and_portfolios import (
    infer_account_owner_from_name,
    infer_account_type_from_name,
)
from ebenezer.db.backup_validators import (
    BACKUP_SCHEMA_VERSION,
    CURRENT_BACKUP_SCHEMA_REVISION,
    migrate_backup_dict,
    unwrap_compressed_backup_envelope,
)
from ebenezer.db.categories_and_payees import (
    CANONICAL_NON_SPEND_SEED_KEYS,
    infer_standard_expense_category_and_tier,
    normalize_category_key,
    normalize_transfer_mirror_payee,
    normalize_unlinked_transfer_fields,
    spend_tier_for_unselected_account_type,
    unselected_account_category,
    validate_security_account_types,
)
from ebenezer.db.connection import (
    compute_transaction_fingerprint,
    infer_default_tax_group_for_category,
    utc_now_iso,
)
from ebenezer.finance.date_utils import eastern_today
from ebenezer.progress_tracker import ProgressThrottler, progress_scope
from ebenezer.ticker_metadata import infer_ticker_asset_class
from ebenezer.tx_type_inference import infer_cash_tx_type, infer_tx_type

REAL_MD_ACCOUNT_TYPES: Set[str] = {"b", "c", "v", "l", "a"}


def _has_csplit_between(dt_a: str, dt_b: str, split_dates: List[str]) -> bool:
    if not split_dates:
        return False
    lo, hi = (dt_a, dt_b) if dt_a <= dt_b else (dt_b, dt_a)
    return any(lo <= sp_dt <= hi for sp_dt in split_dates)


def sanitize_moneydance_csnap_series(
    snaps: List[Tuple[str, float]],
    trade_prices: Optional[List[Tuple[str, float]]] = None,
    split_dates: Optional[List[str]] = None,
) -> List[Tuple[str, float]]:
    """
    Sanitizes Moneydance `csnap` `(date_iso, usd_price)` quotes for a single security:
      1. Drops Moneydance's `urt == 0.01` (`$100.00`) creation placeholder when split-free
         neighboring quotes or register trade `price_per_share` observations are `< $33.33`
         or `> $300.00`.
      2. Drops isolated decimal-shift spikes (`p_i / neighbor_ref > 4.0` or `neighbor_ref / p_i > 4.0`)
         when surrounding quotes and/or register trade prices agree within `2.0x` and no `csplit`
         occurred across the comparison window (e.g., `VEA` `$64.03 -> $688.65 -> $68.87`).
    """
    if not snaps:
        return []
    sp_dts = sorted(split_dates or ())
    trades = sorted(
        [(str(d)[:10], float(p)) for d, p in (trade_prices or ()) if d and float(p) > 0.0],
        key=lambda x: x[0],
    )
    pts = [(str(d)[:10], float(p)) for d, p in snaps if d and float(p) > 0.0]
    if not pts:
        return []

    def _split_free_trade_refs(target_dt: str) -> List[float]:
        return [
            tp
            for td, tp in trades
            if not _has_csplit_between(target_dt, td, sp_dts)
        ]

    # Pass 1: Drop $100.00 (`urt == 0.01`) creation placeholders contradicted by split-free refs
    filtered_100: List[Tuple[str, float]] = []
    for idx, (dt_i, p_i) in enumerate(pts):
        if abs(p_i - 100.0) < 1e-6:
            local_refs: List[float] = []
            for j in range(idx - 1, -1, -1):
                if abs(pts[j][1] - 100.0) >= 1e-6:
                    if not _has_csplit_between(pts[j][0], dt_i, sp_dts):
                        local_refs.append(pts[j][1])
                    break
            for j in range(idx + 1, len(pts)):
                if abs(pts[j][1] - 100.0) >= 1e-6:
                    if not _has_csplit_between(dt_i, pts[j][0], sp_dts):
                        local_refs.append(pts[j][1])
                    break
            local_refs.extend(_split_free_trade_refs(dt_i))
            if local_refs and all(r < (100.0 / 3.0) or r > 300.0 for r in local_refs):
                continue
        filtered_100.append((dt_i, p_i))
    pts = filtered_100
    if not pts:
        return []

    # Pass 2: Iteratively prune isolated >4x decimal-shift spikes against consistent 2x surroundings
    for _ in range(3):
        if not pts:
            break
        next_pts: List[Tuple[str, float]] = []
        changed = False
        n = len(pts)
        for idx, (dt_i, p_i) in enumerate(pts):
            drop = False
            if 0 < idx < n - 1:
                dt_prev, p_prev = pts[idx - 1]
                dt_next, p_next = pts[idx + 1]
                if (
                    p_prev > 0.0
                    and p_next > 0.0
                    and not _has_csplit_between(dt_prev, dt_next, sp_dts)
                    and (max(p_prev, p_next) / min(p_prev, p_next)) <= 2.0
                ):
                    neighbor_ref = math.sqrt(p_prev * p_next)
                    if (p_i / neighbor_ref) > 4.0 or (neighbor_ref / p_i) > 4.0:
                        drop = True
            if not drop and n >= 3 and (idx == 0 or idx == n - 1):
                n1_dt, n1_p = pts[1] if idx == 0 else pts[n - 2]
                n2_dt, n2_p = pts[2] if idx == 0 else pts[n - 3]
                span_a, span_b = (dt_i, n2_dt) if idx == 0 else (n2_dt, dt_i)
                if (
                    n1_p > 0.0
                    and n2_p > 0.0
                    and not _has_csplit_between(span_a, span_b, sp_dts)
                    and (max(n1_p, n2_p) / min(n1_p, n2_p)) <= 2.0
                ):
                    if (p_i / n1_p) > 4.0 or (n1_p / p_i) > 4.0:
                        drop = True
            if not drop:
                t_refs = _split_free_trade_refs(dt_i)
                if t_refs:
                    t_min, t_max = min(t_refs), max(t_refs)
                    if t_min > 0.0 and (t_max / t_min) <= 2.0:
                        adj_agrees = False
                        if idx > 0 and not _has_csplit_between(pts[idx - 1][0], dt_i, sp_dts):
                            p_adj = pts[idx - 1][1]
                            if p_adj > 0.0 and (max(p_i, p_adj) / min(p_i, p_adj)) <= 2.0:
                                adj_agrees = True
                        if idx + 1 < n and not _has_csplit_between(dt_i, pts[idx + 1][0], sp_dts):
                            p_adj = pts[idx + 1][1]
                            if p_adj > 0.0 and (max(p_i, p_adj) / min(p_i, p_adj)) <= 2.0:
                                adj_agrees = True
                        if not adj_agrees:
                            t_ref = sorted(t_refs)[len(t_refs) // 2]
                            if (p_i / t_ref) > 4.0 or (t_ref / p_i) > 4.0:
                                drop = True
            if drop:
                changed = True
            else:
                next_pts.append((dt_i, p_i))
        pts = next_pts
        if not changed:
            break
    return pts


def is_moneydance_json_dict(payload: Any) -> bool:
    """Returns `True` when `payload` is a Moneydance JSON export dictionary (`all_items` list)."""
    if not isinstance(payload, dict):
        return False
    items = payload.get("all_items")
    if not isinstance(items, list):
        return False
    if not items:
        return "metadata" in payload or "local_settings" in payload
    return any(isinstance(it, dict) and "obj_type" in it for it in items[:25])


_MD_RATE_ACCOUNT_TYPES: Set[str] = {
    ACCOUNT_TYPE_CHECKING,
    ACCOUNT_TYPE_SAVINGS,
    ACCOUNT_TYPE_CASH,
    ACCOUNT_TYPE_LOAN,
    ACCOUNT_TYPE_CREDIT_CARD,
}


def _extract_apy_yield(md_acct: Dict[str, Any], wc_type: str) -> float:
    """Extracts Moneydance percentage APR/APY ('apr', 'rate', 'interest_rate') as decimal [0.0, 1.0]."""
    if wc_type not in _MD_RATE_ACCOUNT_TYPES:
        return 0.0
    for key in ("apr", "rate", "interest_rate"):
        raw_val = md_acct.get(key)
        if raw_val is None or isinstance(raw_val, bool):
            continue
        if isinstance(raw_val, str):
            s_val = raw_val.strip().rstrip("%").strip()
            if not s_val:
                continue
            try:
                pct_val = float(s_val)
            except ValueError:
                continue
        else:
            try:
                pct_val = float(raw_val)
            except (TypeError, ValueError):
                continue
        if not math.isfinite(pct_val):
            continue
        if pct_val <= 0.0:
            return 0.0
        return round(min(1.0, max(0.0, pct_val / 100.0)), 6)
    return 0.0


def _md_truthy(val: Any) -> bool:
    return str(val or "").strip().lower() in ("y", "yes", "1", "true")


def _get_md_visibility_flags(md_acct: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts all three Moneydance visibility flags (`is_inactive`, `hide_on_hp`, `hide`)."""
    is_inactive = _md_truthy(md_acct.get("is_inactive"))
    hide_on_hp = _md_truthy(md_acct.get("hide_on_hp"))
    is_hidden = _md_truthy(md_acct.get("hide"))
    badges: List[str] = []
    if is_inactive:
        badges.append("Inactive")
    if hide_on_hp:
        badges.append("Hidden on summary")
    if is_hidden:
        badges.append("Hidden")
    return {
        "is_inactive": is_inactive,
        "hide_on_hp": hide_on_hp,
        "is_hidden": is_hidden,
        "is_active_visible": not (is_inactive or hide_on_hp or is_hidden),
        "visibility_badges": badges,
    }


def _infer_default_owner(md_acct: Dict[str, Any], wc_type: str) -> str:
    label = f"{md_acct.get('name') or ''} {md_acct.get('acct_desc') or ''} {md_acct.get('comment') or ''}"
    return infer_account_owner_from_name(label, wc_type)


def _parse_md_date(raw: Any, default: str = "1970-01-01") -> str:
    s = str(raw or "").strip()
    if not s:
        return default
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        candidate = s[:10]
        try:
            datetime.strptime(candidate, "%Y-%m-%d")
            return candidate
        except ValueError:
            pass
    if len(s) == 8 and s.isdigit():
        candidate = f"{s[:4]}-{s[4:6]}-{s[6:8]}"
        try:
            datetime.strptime(candidate, "%Y-%m-%d")
            return candidate
        except ValueError:
            pass
    if s.lstrip("-").isdigit() and len(s.lstrip("-")) >= 9:
        try:
            num = int(s)
            ts = num / 1000.0 if abs(num) > 10_000_000_000 else float(num)
            return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        except (ValueError, OSError, OverflowError):
            pass
    return default


def _infer_ebenezer_account_type(md_acct: Dict[str, Any]) -> str:
    md_type = str(md_acct.get("type") or "b").strip().lower()
    label = f"{md_acct.get('name') or ''} {md_acct.get('acct_desc') or ''} {md_acct.get('comment') or ''}"
    return infer_account_type_from_name(label, md_type_code=md_type)


def _infer_md_security_asset_class(ticker: str, sec_name: str, sec_acct: Optional[Dict[str, Any]] = None) -> str:
    sym = (ticker or "").strip().upper()
    if sym in CASH_TICKERS:
        return ASSET_CLASS_CASH
    if sym in BOND_TICKERS:
        return ASSET_CLASS_BOND

    label = (sec_name or "").lower()
    if sec_acct:
        if str(sec_acct.get("bond_type") or "").strip():
            return ASSET_CLASS_BOND
        sec_type_code = str(sec_acct.get("sec_type") or "").strip().lower()
        if sec_type_code in ("bond", "cd", "moneymarket"):
            return ASSET_CLASS_CASH if sec_type_code == "moneymarket" else ASSET_CLASS_BOND

    if re.search(r"money\s*market|cash\s*reserves|treasury\s*bill|t-bill|\bmmf\b|sweep|settlement\s*fund", label):
        return ASSET_CLASS_CASH
    if (
        re.search(
            r"\bbond\b|fixed\s*income|treasury\s*note|treasury\s*bond|\bmuni\b|municipal|intermediate[- ]term|short[- ]term\s*gov|corporate\s*debt|\btips\b|inflation[- ]protected",
            label,
        )
        and "stock" not in label
        and "equity" not in label
    ):
        return ASSET_CLASS_BOND

    return infer_ticker_asset_class(sym)


_MD_WRAPPER_SEGMENTS = frozenset({"expense", "expenses", "personal", "household", "root"})
_MD_EMPTY_SINGLETON_SEGMENTS = frozenset({"expense", "expenses", "root"})


def _map_md_category(
    split_acct_id: str,
    acct_by_id: Dict[str, Dict[str, Any]],
    is_inflow: bool,
    seeded_category_rules: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Maps a Moneydance split account/category node:
      - Inflows (`type == 'i'` or `is_inflow`) map to Ebenezer Money's statutory tax/income buckets
        (`dividend`, `interest`, `social_security`, `pension`, `salary`, `other_inflow`).
      - Expense categories preserve the user's exact hierarchical `Parent: Subcategory` name
        (`auto:fuel` with `display_name = "Auto: Fuel"`), using keyword heuristics strictly
        to infer initial `essential` vs. `discretionary` `flow_group` in `category_rules`.
    """
    orig_parts: List[str] = []
    seen: Set[str] = set()
    cur_id = split_acct_id
    split_type = ""
    while cur_id and cur_id in acct_by_id and cur_id not in seen:
        seen.add(cur_id)
        node = acct_by_id[cur_id]
        ntype = str(node.get("type") or "").strip().lower()
        if not split_type:
            split_type = ntype
        if ntype == "r":
            break
        nm_orig = " ".join(str(node.get("name") or "").strip().split())
        if nm_orig:
            orig_parts.append(nm_orig)
        cur_id = str(node.get("parentid") or "").strip()

    ordered_orig: List[str] = []
    for raw_seg in reversed(orig_parts):
        for sub_seg in raw_seg.split(":"):
            clean_sub = " ".join(sub_seg.strip().split())
            if clean_sub:
                ordered_orig.append(clean_sub)
    parts_lower = [p.lower() for p in ordered_orig]
    path_text = " : ".join(parts_lower)
    leaf_name = parts_lower[-1] if parts_lower else ""
    if split_type == "i" or is_inflow:
        if re.search(r"divid|\bdiv\b|cap\s*gain", path_text):
            return "dividend"
        if re.search(r"interest|\bint\b|yield", path_text):
            return "interest"
        if re.search(r"social\s*security|\bssa\b|\bssdi\b", path_text):
            return "social_security"
        if re.search(r"pension|annuit|retirement\s*income|ira\s*distrib|401k\s*distrib", path_text):
            return "pension"
        # Bank/card bonuses, cashback, rewards, and benefit/expense reimbursements are non-salary inflows
        if re.search(
            r"reimb|refund|rebate|reward|cash\s*back|cashback|card\s*bonus|bank\s*bonus|sign[- ]?up|referral|credit|gift|inherit|tax\s*refund|insurance\s*claim|benefit|hsa\s*contrib|employer\s*match",
            path_text,
        ):
            return "other_inflow"
        if re.search(
            r"\bsalar|\bwage|\bpaycheck|\bpayroll|\bw-2\b|earned\s*income|self[- ]employ|consulting\s*income|business\s*income|work\s*bonus|annual\s*bonus|performance\s*bonus",
            leaf_name or path_text,
        ):
            return "salary"
        return "other_inflow"

    meaningful_orig = list(ordered_orig)
    while len(meaningful_orig) > 1 and meaningful_orig[0].lower() in _MD_WRAPPER_SEGMENTS:
        meaningful_orig.pop(0)
    if len(meaningful_orig) == 1 and meaningful_orig[0].lower() in _MD_EMPTY_SINGLETON_SEGMENTS:
        meaningful_orig = []

    if meaningful_orig:
        display_label = ": ".join(meaningful_orig)
        try:
            cat_key = normalize_category_key(display_label)
        except ValueError:
            cat_key = "uncategorized"
        cat_key = LEGACY_IMPORT_CATEGORY_ALIASES.get(cat_key, cat_key)
        if cat_key in CANONICAL_NON_SPEND_SEED_KEYS and cat_key != "capex":
            cat_key = f"{cat_key}_expense"
        if seeded_category_rules is not None and cat_key not in CANONICAL_NON_SPEND_SEED_KEYS:
            if cat_key not in seeded_category_rules:
                _, inferred_tier = infer_standard_expense_category_and_tier(display_label)
                seeded_category_rules[cat_key] = (inferred_tier, display_label)
        return cat_key
    return "uncategorized"


def _normalize_security_symbol(raw_ticker: str, name: str, curr_id: str, used_fallback_syms: Set[str]) -> str:
    cleaned = re.sub(r"\s+", "", (raw_ticker or "").strip().upper())
    if cleaned.startswith("^"):
        cleaned = cleaned[1:]
    if cleaned and cleaned not in ("NONE", "N/A", "NULL", "CASH"):
        return cleaned

    slug = re.sub(r"[^A-Z0-9]+", "_", (name or "").upper()).strip("_")[:12]
    if not slug:
        slug = re.sub(r"[^A-Z0-9]+", "", (curr_id or "SEC").upper())[:8] or "SEC"
    candidate = f"MD_{slug}"
    if candidate in used_fallback_syms:
        suffix = re.sub(r"[^A-Z0-9]+", "", (curr_id or "").upper())[-4:] or str(len(used_fallback_syms) + 1)
        candidate = f"MD_{slug[:9]}_{suffix}"
    used_fallback_syms.add(candidate)
    return candidate


def _extract_txn_splits(txn: Dict[str, Any]) -> List[Dict[str, Any]]:
    indices: Set[int] = set()
    for key in txn.keys():
        dot_pos = key.find(".")
        if dot_pos > 0:
            prefix = key[:dot_pos]
            if prefix.isdigit():
                indices.add(int(prefix))

    splits: List[Dict[str, Any]] = []
    for idx in sorted(indices):
        acct_id = str(txn.get(f"{idx}.acctid") or "").strip()
        if not acct_id and f"{idx}.pamt" not in txn:
            continue
        try:
            pamt = int(round(float(txn.get(f"{idx}.pamt") or 0)))
        except (TypeError, ValueError):
            pamt = 0
        try:
            samt = int(round(float(txn.get(f"{idx}.samt") or 0)))
        except (TypeError, ValueError):
            samt = 0
        splits.append(
            {
                "idx": idx,
                "id": str(txn.get(f"{idx}.id") or f"{txn.get('id', '')}:{idx}"),
                "acctid": acct_id,
                "pamt": pamt,
                "samt": samt,
                "desc": str(txn.get(f"{idx}.desc") or "").strip(),
                "memo": str(txn.get(f"{idx}.memo") or "").strip(),
                "splittype": str(txn.get(f"{idx}.splittype") or "").strip().lower(),
            }
        )
    return splits


def convert_moneydance_to_backup_dict(
    md_data: Dict[str, Any],
    include_inactive: bool = False,
    selected_md_account_ids: Optional[Set[str]] = None,
    account_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Converts a Moneydance JSON dictionary into an Ebenezer Money `ebenezer_backup_v1`
    dictionary ready for `import_backup_dict()`.
    """
    if not is_moneydance_json_dict(md_data):
        raise ValueError("Invalid Moneydance JSON payload: missing 'all_items' array.")

    with progress_scope("moneydance_convert", "Converting Moneydance archive…"):
        return _convert_moneydance_to_backup_dict_impl(
            md_data=md_data,
            include_inactive=include_inactive,
            selected_md_account_ids=selected_md_account_ids,
            account_overrides=account_overrides,
        )


def _convert_moneydance_to_backup_dict_impl(
    md_data: Dict[str, Any],
    include_inactive: bool = False,
    selected_md_account_ids: Optional[Set[str]] = None,
    account_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    all_items = md_data["all_items"]
    now_iso = utc_now_iso()
    today_iso = eastern_today().isoformat()

    curr_raw_list: List[Dict[str, Any]] = []
    csnap_raw_list: List[Dict[str, Any]] = []
    csplit_raw_list: List[Dict[str, Any]] = []
    acct_by_id: Dict[str, Dict[str, Any]] = {}
    txn_raw_list: List[Dict[str, Any]] = []

    for it in all_items:
        if not isinstance(it, dict):
            continue
        ot = str(it.get("obj_type") or "").strip().lower()
        if ot == "curr":
            curr_raw_list.append(it)
        elif ot == "csnap":
            csnap_raw_list.append(it)
        elif ot == "csplit":
            csplit_raw_list.append(it)
        elif ot == "acct":
            aid = str(it.get("id") or "").strip()
            if aid:
                acct_by_id[aid] = it
        elif ot == "txn":
            txn_raw_list.append(it)

    # 1. Index currencies and securities
    curr_by_id: Dict[str, Dict[str, Any]] = {}
    used_fallback_syms: Set[str] = set()
    for c in sorted(curr_raw_list, key=lambda x: str(x.get("id") or "")):
        cid = str(c.get("id") or "").strip()
        if not cid:
            continue
        ctype = str(c.get("type") or "c").strip().lower()
        try:
            dec = max(0, int(c.get("dec") if c.get("dec") is not None else 2))
        except (TypeError, ValueError):
            dec = 2
        name = str(c.get("name") or cid).strip()
        ticker = (
            _normalize_security_symbol(str(c.get("ticker") or ""), name, cid, used_fallback_syms)
            if ctype == "s"
            else str(c.get("currid") or "USD").strip().upper()
        )
        spot_price = 0.0
        try:
            rrate = float(c.get("rrate") or 0.0)
            if rrate > 0.0:
                spot_price = 1.0 / rrate
        except (TypeError, ValueError):
            spot_price = 0.0
        asof_dt = _parse_md_date(c.get("asof_dt") or c.get("price_date"), today_iso)
        curr_by_id[cid] = {
            "id": cid,
            "type": ctype,
            "dec": dec,
            "scale": float(10**dec),
            "name": name,
            "ticker": ticker,
            "spot_price": spot_price,
            "asof_dt": asof_dt,
        }

    # Index historical currency/security snapshots (`urt` -> USD price = `1 / urt`)
    snaps_by_curr: Dict[str, List[Tuple[str, float]]] = {}
    for sn in csnap_raw_list:
        cid = str(sn.get("curr") or "").strip()
        if cid not in curr_by_id:
            continue
        dt_iso = _parse_md_date(sn.get("dt"), "")
        if not dt_iso or dt_iso > today_iso:
            continue
        try:
            urt = float(sn.get("urt") or 0.0)
        except (TypeError, ValueError):
            urt = 0.0
        if urt > 0.0:
            usd_p = 1.0 / urt
            if 0.0 < usd_p < 1e9:
                snaps_by_curr.setdefault(cid, []).append((dt_iso, usd_p))

    for cid in snaps_by_curr:
        dedup_dt: Dict[str, float] = {}
        for dt_iso, p in sorted(snaps_by_curr[cid], key=lambda x: x[0]):
            dedup_dt[dt_iso] = p
        snaps_by_curr[cid] = sorted(dedup_dt.items(), key=lambda x: x[0])

    # Index stock splits (`csplit`) by security `curr` / `curr_id` ID
    splits_by_curr: Dict[str, List[Tuple[str, float, str]]] = {}
    for sp in csplit_raw_list:
        cid = str(sp.get("curr") or sp.get("curr_id") or "").strip()
        if cid not in curr_by_id:
            continue
        dt_iso = _parse_md_date(sp.get("dt"), "")
        if not dt_iso or dt_iso > today_iso:
            continue
        mult = 1.0
        try:
            old_sh = float(sp.get("oldshrs") or -1.0)
            new_sh = float(sp.get("newshrs") or -1.0)
            num_sh = float(sp.get("num") or -1.0)
            den_sh = float(sp.get("den") or -1.0)
            ratio = float(sp.get("ratio") or 1.0)
            if old_sh > 0.0 and new_sh > 0.0:
                mult = new_sh / old_sh
            elif num_sh > 0.0 and den_sh > 0.0:
                mult = num_sh / den_sh
            elif ratio > 0.0:
                mult = ratio
        except (TypeError, ValueError):
            mult = 1.0
        if abs(mult - 1.0) > 1e-9:
            sp_id = str(sp.get("id") or f"csplit:{cid}:{dt_iso}")
            splits_by_curr.setdefault(cid, []).append((dt_iso, mult, sp_id))

    for cid in splits_by_curr:
        splits_by_curr[cid].sort(key=lambda x: (x[0], x[2]))

    # 2. Filter active & visible real accounts (`b`, `c`, `v`, `l`, `a`) or explicit user selection
    norm_selected_ids: Optional[Set[str]] = (
        {str(x).strip() for x in selected_md_account_ids if str(x).strip()}
        if selected_md_account_ids is not None
        else None
    )
    overrides_map: Dict[str, Dict[str, Any]] = {
        str(k).strip(): (dict(v) if isinstance(v, dict) else {})
        for k, v in (account_overrides or {}).items()
    }

    real_md_accts: List[Dict[str, Any]] = []
    for aid, acct in acct_by_id.items():
        atype = str(acct.get("type") or "").strip().lower()
        if atype not in REAL_MD_ACCOUNT_TYPES:
            continue
        if norm_selected_ids is not None:
            if aid not in norm_selected_ids:
                continue
        elif not include_inactive:
            if not _get_md_visibility_flags(acct)["is_active_visible"]:
                continue
        real_md_accts.append(acct)

    # Sort deterministically by account name (case-insensitive) then Moneydance ID
    real_md_accts.sort(key=lambda a: (str(a.get("name") or "").strip().lower(), str(a.get("id") or "")))

    md_to_wc_acct_id: Dict[str, int] = {}
    accounts_out: List[Dict[str, Any]] = []
    used_acct_names: Dict[str, int] = {}

    for idx, md_acct in enumerate(real_md_accts, start=1):
        md_id = str(md_acct["id"]).strip()
        md_to_wc_acct_id[md_id] = idx
        raw_name = str(md_acct.get("name") or f"Account {idx}").strip() or f"Account {idx}"
        name_key = raw_name.lower()
        if name_key in used_acct_names:
            used_acct_names[name_key] += 1
            final_name = f"{raw_name} ({used_acct_names[name_key]})"
        else:
            used_acct_names[name_key] = 1
            final_name = raw_name

        ovr = overrides_map.get(md_id, {})
        wc_type = str(ovr.get("account_type") or _infer_ebenezer_account_type(md_acct)).strip().lower()
        if wc_type not in VALID_ACCOUNT_TYPES:
            raise ValueError(f"Invalid account_type override '{wc_type}' for account '{final_name}'.")

        owner_val = str(ovr.get("owner") or _infer_default_owner(md_acct, wc_type)).strip().lower()
        if owner_val not in VALID_ACCOUNT_OWNERS:
            raise ValueError(f"Invalid owner '{owner_val}' for account '{final_name}'.")
        if wc_type in INDIVIDUAL_ONLY_ACCOUNT_TYPES and owner_val == ACCOUNT_OWNER_JOINT:
            if "owner" in ovr:
                raise ValueError(
                    f"Account '{final_name}' ({wc_type}) cannot be 'joint'; choose 'person_1' or 'person_2'."
                )
            owner_val = ACCOUNT_OWNER_PERSON_1

        vis_flags = _get_md_visibility_flags(md_acct)
        if "is_closed" in ovr and ovr["is_closed"] is not None:
            is_closed_int = 1 if bool(ovr["is_closed"]) else 0
        else:
            is_closed_int = 0 if vis_flags["is_active_visible"] else 1

        inst = (
            str(md_acct.get("bank_name") or md_acct.get("broker") or md_acct.get("inst_name") or "").strip()
        )
        notes = str(md_acct.get("comment") or md_acct.get("acct_desc") or "").strip()
        apy_val = _extract_apy_yield(md_acct, wc_type)

        accounts_out.append(
            {
                "id": idx,
                "name": final_name,
                "account_type": wc_type,
                "owner": owner_val,
                "is_closed": is_closed_int,
                "portfolio_id": PRIMARY_PORTFOLIO_ID if wc_type in INVESTMENT_ACCOUNT_TYPES else None,
                "institution": inst,
                "apy_yield": apy_val,
                "notes": notes,
                "csv_column_mapping_json": "{}",
                "last_reconciled_date": "",
                "last_statement_balance": None,
                "last_download_start": "",
                "last_download_end": "",
                "last_download_ledger_bal": None,
                "last_download_as_of": "",
                "version": 1,
                "updated_at": now_iso,
            }
        )

    def _acct_scale(md_acct: Optional[Dict[str, Any]]) -> float:
        if not md_acct:
            return 100.0
        cid = str(md_acct.get("currid") or md_acct.get("curr") or "").strip()
        c_info = curr_by_id.get(cid)
        return float(c_info["scale"]) if c_info else 100.0

    # 3. Collect candidate register rows (with pair links for active-to-active transfers)
    draft_rows: List[Dict[str, Any]] = []
    paired_links: List[Tuple[int, int]] = []
    mirror_to_parent_links: List[Tuple[int, int]] = []
    draft_splits: List[Dict[str, Any]] = []
    sec_events_by_acct_curr: Dict[Tuple[int, str], List[Tuple[str, int, float]]] = {}
    referenced_sec_curr_ids: Set[str] = set()
    last_trade_price_by_curr: Dict[str, Tuple[str, float]] = {}
    trade_prices_by_curr: Dict[str, List[Tuple[str, float]]] = {}
    seeded_category_rules: Dict[str, Any] = {}

    def _append_draft(row: Dict[str, Any], sec_curr_id: Optional[str] = None) -> int:
        d_idx = len(draft_rows)
        draft_rows.append(row)
        sh = float(row.get("shares_delta") or 0.0)
        if sec_curr_id and abs(sh) > 1e-9:
            referenced_sec_curr_ids.add(sec_curr_id)
            sec_events_by_acct_curr.setdefault((int(row["account_id"]), sec_curr_id), []).append(
                (str(row["posted_date"]), d_idx, sh)
            )
            pr = float(row.get("price_per_share") or 0.0)
            if pr > 0.0:
                dt_row = min(str(row["posted_date"])[:10], today_iso)
                trade_prices_by_curr.setdefault(sec_curr_id, []).append((dt_row, pr))
                prev_tp = last_trade_price_by_curr.get(sec_curr_id)
                if prev_tp is None or dt_row >= prev_tp[0]:
                    last_trade_price_by_curr[sec_curr_id] = (dt_row, pr)
        return d_idx

    # 3a. Emit opening cash balances (`sbal`) for active accounts when non-zero
    for md_acct in real_md_accts:
        md_id = str(md_acct["id"]).strip()
        wc_aid = md_to_wc_acct_id[md_id]
        try:
            sbal = int(round(float(md_acct.get("sbal") or 0)))
        except (TypeError, ValueError):
            sbal = 0
        if sbal != 0:
            scale_p = _acct_scale(md_acct)
            open_amt = round(sbal / scale_p, 2)
            if abs(open_amt) >= 0.005:
                open_dt = _parse_md_date(
                    md_acct.get("creation_date") or md_acct.get("date_created"),
                    "1970-01-01",
                )
                _append_draft(
                    {
                        "account_id": wc_aid,
                        "posted_date": open_dt,
                        "sort_tie": 0,
                        "tx_type": TX_TYPE_OPENING_CASH,
                        "payee": "Opening Cash Balance",
                        "amount": open_amt,
                        "category": "opening",
                        "ticker": "",
                        "asset_class": ASSET_CLASS_CASH,
                        "shares_delta": 0.0,
                        "price_per_share": 0.0,
                        "fee": 0.0,
                        "cost_basis_delta": 0.0,
                        "transfer_account_id": None,
                        "reconciled": 1,
                        "memo": "Moneydance starting balance",
                        "external_id": f"md:sbal:{md_id}",
                    }
                )

    # Sort `txn` records chronologically for deterministic decomposition
    txn_sorted = sorted(
        txn_raw_list,
        key=lambda t: (
            _parse_md_date(t.get("dt") or t.get("td"), "1970-01-01"),
            str(t.get("dtentered") or ""),
            str(t.get("id") or ""),
        ),
    )

    # 3b. Decompose double-entry `txn` records
    total_md_txns = len(txn_sorted)
    md_txn_throttler = ProgressThrottler(every_n=250)
    for tx_ord, txn in enumerate(txn_sorted, start=1):
        md_txn_throttler.tick(
            tx_ord,
            total_md_txns,
            lambda c, t: f"Converting Moneydance archive ({c:,} of {t:,} entries)…",
            phase="moneydance_convert",
        )
        tx_md_id = str(txn.get("id") or f"idx-{tx_ord}").strip()
        pid = str(txn.get("acctid") or "").strip()
        p_acct = acct_by_id.get(pid)
        if not p_acct:
            continue

        posted_date = _parse_md_date(txn.get("dt") or txn.get("td"), "1970-01-01")
        payee_base = str(txn.get("desc") or "").strip()
        memo_base = str(txn.get("memo") or "").strip()
        reconciled_int = 1 if str(txn.get("stat") or "").strip().upper() == "X" else 0
        xfer_type = str(txn.get("xfer_type") or "").strip().lower()
        qif_action = str(txn.get("qif_invst_action") or "").strip()
        is_reinvest_flag = _md_truthy(txn.get("reinvest"))

        splits = _extract_txn_splits(txn)
        if not splits:
            continue

        p_is_active = pid in md_to_wc_acct_id

        # Case 1: Parent account P is inactive/hidden/unselected — emit cash flows with category named after unselected account
        if not p_is_active:
            p_name = str(p_acct.get("name") or "Closed Account").strip()
            p_cat = unselected_account_category(p_name)
            p_type = str(p_acct.get("type") or "").strip().lower()
            p_tier = spend_tier_for_unselected_account_type(p_type)
            for sp in splits:
                sid = sp["acctid"]
                if sid not in md_to_wc_acct_id:
                    continue
                s_acct = acct_by_id.get(sid)
                scale_s = _acct_scale(s_acct)
                s_amt = round(sp["samt"] / scale_s, 2)
                if abs(s_amt) < 0.005:
                    continue
                if p_cat not in seeded_category_rules:
                    seeded_category_rules[p_cat] = p_tier
                sp_payee = normalize_transfer_mirror_payee(payee_base or sp["desc"], p_name)
                sp_memo = memo_base or sp["memo"]
                row_tx_type = infer_cash_tx_type(s_amt)
                _append_draft(
                    {
                        "account_id": md_to_wc_acct_id[sid],
                        "posted_date": posted_date,
                        "sort_tie": tx_ord,
                        "tx_type": row_tx_type,
                        "payee": sp_payee,
                        "amount": s_amt,
                        "category": p_cat,
                        "ticker": "",
                        "asset_class": ASSET_CLASS_CASH,
                        "shares_delta": 0.0,
                        "price_per_share": 0.0,
                        "fee": 0.0,
                        "cost_basis_delta": 0.0,
                        "transfer_account_id": None,
                        "reconciled": reconciled_int,
                        "memo": sp_memo,
                        "external_id": f"md:inact-xfr:{tx_md_id}:{sp['idx']}",
                    }
                )
            continue

        # Case 2: Parent account P is active
        wc_pid = md_to_wc_acct_id[pid]
        p_type = str(p_acct.get("type") or "b").strip().lower()
        p_name = str(p_acct.get("name") or f"Account {wc_pid}").strip()
        scale_p = _acct_scale(p_acct)

        real_xfr_splits: List[Dict[str, Any]] = []
        other_splits: List[Dict[str, Any]] = []
        for sp in splits:
            s_acct = acct_by_id.get(sp["acctid"])
            s_type = str(s_acct.get("type") or "").strip().lower() if s_acct else ""
            if s_type in REAL_MD_ACCOUNT_TYPES:
                real_xfr_splits.append(sp)
            else:
                other_splits.append(sp)

        sec_splits_nonzero: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
        if p_type == "v":
            for sp in other_splits:
                s_acct = acct_by_id.get(sp["acctid"])
                if s_acct and str(s_acct.get("type") or "").strip().lower() == "s" and sp["samt"] != 0:
                    sec_cid = str(s_acct.get("currid") or s_acct.get("curr") or "").strip()
                    sec_curr = curr_by_id.get(sec_cid)
                    if sec_curr:
                        sec_splits_nonzero.append((sp, s_acct, sec_curr))

        if not (p_type == "v" and sec_splits_nonzero):
            valid_legs: List[Dict[str, Any]] = []
            for sp in splits:
                sid = sp["acctid"]
                s_acct = acct_by_id.get(sid)
                s_type = str(s_acct.get("type") or "").strip().lower() if s_acct else ""
                if s_type in REAL_MD_ACCOUNT_TYPES:
                    s_name = str(s_acct.get("name") or "External Account").strip() if s_acct else "External Account"
                    p_amt = round(sp["pamt"] / scale_p, 2)
                    scale_s = _acct_scale(s_acct)
                    s_amt = round(sp["samt"] / scale_s, 2)
                    sp_payee = payee_base or sp["desc"] or f"Transfer — {s_name}"
                    flat_memo = memo_base or sp["memo"]
                    leg_memo = sp["memo"] or (sp["desc"] if sp["desc"] and sp["desc"] != payee_base else "") or memo_base
                    if sid in md_to_wc_acct_id and sid != pid:
                        if abs(p_amt) < 0.005 and abs(s_amt) < 0.005:
                            continue
                        valid_legs.append(
                            {
                                "kind": "active_transfer",
                                "p_amt": p_amt,
                                "s_amt": s_amt,
                                "wc_sid": md_to_wc_acct_id[sid],
                                "category": "transfer",
                                "sp_payee": sp_payee,
                                "mirror_payee": normalize_transfer_mirror_payee(payee_base or sp["desc"], p_name),
                                "flat_memo": flat_memo,
                                "leg_memo": leg_memo,
                                "sp_idx": sp["idx"],
                            }
                        )
                    elif sid == pid:
                        net_self = round(p_amt + s_amt, 2)
                        if abs(net_self) >= 0.005:
                            valid_legs.append(
                                {
                                    "kind": "self_transfer",
                                    "p_amt": net_self,
                                    "s_amt": 0.0,
                                    "wc_sid": None,
                                    "category": "transfer",
                                    "sp_payee": sp_payee,
                                    "mirror_payee": "",
                                    "flat_memo": flat_memo,
                                    "leg_memo": leg_memo,
                                    "sp_idx": sp["idx"],
                                }
                            )
                    else:
                        if abs(p_amt) >= 0.005:
                            s_cat = unselected_account_category(s_name)
                            s_tier = spend_tier_for_unselected_account_type(s_type)
                            if s_cat not in seeded_category_rules:
                                seeded_category_rules[s_cat] = s_tier
                            valid_legs.append(
                                {
                                    "kind": "unselected_transfer",
                                    "p_amt": p_amt,
                                    "s_amt": 0.0,
                                    "wc_sid": None,
                                    "category": s_cat,
                                    "sp_payee": sp_payee,
                                    "mirror_payee": "",
                                    "flat_memo": flat_memo,
                                    "leg_memo": leg_memo,
                                    "sp_idx": sp["idx"],
                                }
                            )
                else:
                    amt = round(sp["pamt"] / scale_p, 2)
                    if abs(amt) < 0.005:
                        continue
                    is_in = amt > 0.0
                    if s_type == "s":
                        sec_cid = str(s_acct.get("currid") or s_acct.get("curr") or "").strip() if s_acct else ""
                        sec_curr = curr_by_id.get(sec_cid)
                        sec_label = sec_curr["name"] if sec_curr else str(s_acct.get("name") or "")
                        cat = "dividend" if is_in else "investment"
                        sp_payee = payee_base or sp["desc"] or (f"Dividend — {sec_label}" if sec_label else "Investment Cash")
                    else:
                        cat = _map_md_category(
                            sp["acctid"],
                            acct_by_id,
                            is_inflow=is_in,
                            seeded_category_rules=seeded_category_rules,
                        )
                        if p_type == "v" and is_in and xfer_type == "xfrtp_dividend":
                            cat = "dividend"
                        cat_name = str(s_acct.get("name") or "").strip() if s_acct else ""
                        sp_payee = payee_base or sp["desc"] or cat_name or ("Deposit" if is_in else "Expense")

                    flat_memo = memo_base or sp["memo"]
                    leg_memo = sp["memo"] or (sp["desc"] if sp["desc"] and sp["desc"] != payee_base else "") or memo_base
                    valid_legs.append(
                        {
                            "kind": "cash_cat",
                            "p_amt": amt,
                            "s_amt": 0.0,
                            "wc_sid": None,
                            "category": cat,
                            "sp_payee": sp_payee,
                            "mirror_payee": "",
                            "flat_memo": flat_memo,
                            "leg_memo": leg_memo,
                            "sp_idx": sp["idx"],
                        }
                    )

            if not valid_legs:
                continue

            split_eligible_legs = [lg for lg in valid_legs if abs(float(lg["p_amt"])) >= 0.005]
            if len(split_eligible_legs) >= 2:
                net_amt = round(sum(float(lg["p_amt"]) for lg in split_eligible_legs), 2)
                parent_tx_type = infer_cash_tx_type(net_amt)
                parent_payee = (
                    payee_base
                    or next((str(lg["sp_payee"]) for lg in split_eligible_legs if lg["sp_payee"]), "")
                    or ("Deposit" if net_amt >= 0.0 else "Split Entry")
                )
                parent_d_idx = _append_draft(
                    {
                        "account_id": wc_pid,
                        "posted_date": posted_date,
                        "sort_tie": tx_ord,
                        "tx_type": parent_tx_type,
                        "payee": parent_payee,
                        "amount": net_amt,
                        "category": "split",
                        "ticker": "",
                        "asset_class": ASSET_CLASS_CASH,
                        "shares_delta": 0.0,
                        "price_per_share": 0.0,
                        "fee": 0.0,
                        "cost_basis_delta": 0.0,
                        "transfer_account_id": None,
                        "reconciled": reconciled_int,
                        "is_split": 1,
                        "memo": memo_base,
                        "external_id": f"md:split:{tx_md_id}",
                    }
                )
                for leg_ord, lg in enumerate(split_eligible_legs):
                    mirror_d_idx: Optional[int] = None
                    if lg["kind"] == "active_transfer" and lg["wc_sid"] is not None:
                        mirror_d_idx = _append_draft(
                            {
                                "account_id": int(lg["wc_sid"]),
                                "posted_date": posted_date,
                                "sort_tie": tx_ord,
                                "tx_type": TX_TYPE_TRANSFER,
                                "payee": lg["mirror_payee"],
                                "amount": float(lg["s_amt"]),
                                "category": "transfer",
                                "ticker": "",
                                "asset_class": ASSET_CLASS_CASH,
                                "shares_delta": 0.0,
                                "price_per_share": 0.0,
                                "fee": 0.0,
                                "cost_basis_delta": 0.0,
                                "transfer_account_id": wc_pid,
                                "reconciled": reconciled_int,
                                "is_split": 0,
                                "memo": lg["leg_memo"],
                                "external_id": f"md:split-xfr:{tx_md_id}:{lg['sp_idx']}:s",
                            }
                        )
                        mirror_to_parent_links.append((mirror_d_idx, parent_d_idx))
                    draft_splits.append(
                        {
                            "parent_draft_idx": parent_d_idx,
                            "split_order": leg_ord,
                            "amount": float(lg["p_amt"]),
                            "category": str(lg["category"]),
                            "memo": str(lg["leg_memo"]),
                            "transfer_account_id": lg["wc_sid"],
                            "mirror_draft_idx": mirror_d_idx,
                        }
                    )
            else:
                for lg in valid_legs:
                    if lg["kind"] == "active_transfer":
                        wc_sid = int(lg["wc_sid"])
                        idx_a = _append_draft(
                            {
                                "account_id": wc_pid,
                                "posted_date": posted_date,
                                "sort_tie": tx_ord,
                                "tx_type": TX_TYPE_TRANSFER,
                                "payee": lg["sp_payee"],
                                "amount": float(lg["p_amt"]),
                                "category": "transfer",
                                "ticker": "",
                                "asset_class": ASSET_CLASS_CASH,
                                "shares_delta": 0.0,
                                "price_per_share": 0.0,
                                "fee": 0.0,
                                "cost_basis_delta": 0.0,
                                "transfer_account_id": wc_sid,
                                "reconciled": reconciled_int,
                                "is_split": 0,
                                "memo": lg["flat_memo"],
                                "external_id": f"md:xfr:{tx_md_id}:{lg['sp_idx']}:p",
                            }
                        )
                        idx_b = _append_draft(
                            {
                                "account_id": wc_sid,
                                "posted_date": posted_date,
                                "sort_tie": tx_ord,
                                "tx_type": TX_TYPE_TRANSFER,
                                "payee": lg["mirror_payee"],
                                "amount": float(lg["s_amt"]),
                                "category": "transfer",
                                "ticker": "",
                                "asset_class": ASSET_CLASS_CASH,
                                "shares_delta": 0.0,
                                "price_per_share": 0.0,
                                "fee": 0.0,
                                "cost_basis_delta": 0.0,
                                "transfer_account_id": wc_pid,
                                "reconciled": reconciled_int,
                                "is_split": 0,
                                "memo": lg["flat_memo"],
                                "external_id": f"md:xfr:{tx_md_id}:{lg['sp_idx']}:s",
                            }
                        )
                        paired_links.append((idx_a, idx_b))
                    elif lg["kind"] == "self_transfer":
                        self_tx_type, self_cat = normalize_unlinked_transfer_fields(
                            TX_TYPE_TRANSFER,
                            float(lg["p_amt"]),
                            "transfer",
                            None,
                        )
                        _append_draft(
                            {
                                "account_id": wc_pid,
                                "posted_date": posted_date,
                                "sort_tie": tx_ord,
                                "tx_type": self_tx_type,
                                "payee": lg["sp_payee"],
                                "amount": float(lg["p_amt"]),
                                "category": self_cat,
                                "ticker": "",
                                "asset_class": ASSET_CLASS_CASH,
                                "shares_delta": 0.0,
                                "price_per_share": 0.0,
                                "fee": 0.0,
                                "cost_basis_delta": 0.0,
                                "transfer_account_id": None,
                                "reconciled": reconciled_int,
                                "is_split": 0,
                                "memo": lg["flat_memo"],
                                "external_id": f"md:selfxfr:{tx_md_id}:{lg['sp_idx']}",
                            }
                        )
                    elif lg["kind"] == "unselected_transfer":
                        row_tx_type = infer_cash_tx_type(float(lg["p_amt"]))
                        _append_draft(
                            {
                                "account_id": wc_pid,
                                "posted_date": posted_date,
                                "sort_tie": tx_ord,
                                "tx_type": row_tx_type,
                                "payee": lg["sp_payee"],
                                "amount": float(lg["p_amt"]),
                                "category": lg["category"],
                                "ticker": "",
                                "asset_class": ASSET_CLASS_CASH,
                                "shares_delta": 0.0,
                                "price_per_share": 0.0,
                                "fee": 0.0,
                                "cost_basis_delta": 0.0,
                                "transfer_account_id": None,
                                "reconciled": reconciled_int,
                                "is_split": 0,
                                "memo": lg["flat_memo"],
                                "external_id": f"md:extxfr:{tx_md_id}:{lg['sp_idx']}",
                            }
                        )
                    else:
                        row_tx_type = infer_cash_tx_type(
                            float(lg["p_amt"]), zero_is_cash_out=True
                        )
                        _append_draft(
                            {
                                "account_id": wc_pid,
                                "posted_date": posted_date,
                                "sort_tie": tx_ord,
                                "tx_type": row_tx_type,
                                "payee": lg["sp_payee"],
                                "amount": float(lg["p_amt"]),
                                "category": lg["category"],
                                "ticker": "",
                                "asset_class": ASSET_CLASS_CASH,
                                "shares_delta": 0.0,
                                "price_per_share": 0.0,
                                "fee": 0.0,
                                "cost_basis_delta": 0.0,
                                "transfer_account_id": None,
                                "reconciled": reconciled_int,
                                "is_split": 0,
                                "memo": lg["flat_memo"],
                                "external_id": f"md:cash:{tx_md_id}:{lg['sp_idx']}",
                            }
                        )
            continue

        # 2a. Real-account transfer splits (for security transactions in investment account P)
        for sp in real_xfr_splits:
            sid = sp["acctid"]
            s_acct = acct_by_id.get(sid)
            s_name = str(s_acct.get("name") or "External Account").strip() if s_acct else "External Account"
            p_amt = round(sp["pamt"] / scale_p, 2)
            scale_s = _acct_scale(s_acct)
            s_amt = round(sp["samt"] / scale_s, 2)
            sp_payee = payee_base or sp["desc"] or f"Transfer — {s_name}"
            sp_memo = memo_base or sp["memo"]

            if sid in md_to_wc_acct_id and sid != pid:
                if abs(p_amt) < 0.005 and abs(s_amt) < 0.005:
                    continue
                wc_sid = md_to_wc_acct_id[sid]
                idx_a = _append_draft(
                    {
                        "account_id": wc_pid,
                        "posted_date": posted_date,
                        "sort_tie": tx_ord,
                        "tx_type": TX_TYPE_TRANSFER,
                        "payee": sp_payee,
                        "amount": p_amt,
                        "category": "transfer",
                        "ticker": "",
                        "asset_class": ASSET_CLASS_CASH,
                        "shares_delta": 0.0,
                        "price_per_share": 0.0,
                        "fee": 0.0,
                        "cost_basis_delta": 0.0,
                        "transfer_account_id": wc_sid,
                        "reconciled": reconciled_int,
                        "memo": sp_memo,
                        "external_id": f"md:xfr:{tx_md_id}:{sp['idx']}:p",
                    }
                )
                mirror_payee = normalize_transfer_mirror_payee(payee_base or sp["desc"], p_name)
                idx_b = _append_draft(
                    {
                        "account_id": wc_sid,
                        "posted_date": posted_date,
                        "sort_tie": tx_ord,
                        "tx_type": TX_TYPE_TRANSFER,
                        "payee": mirror_payee,
                        "amount": s_amt,
                        "category": "transfer",
                        "ticker": "",
                        "asset_class": ASSET_CLASS_CASH,
                        "shares_delta": 0.0,
                        "price_per_share": 0.0,
                        "fee": 0.0,
                        "cost_basis_delta": 0.0,
                        "transfer_account_id": wc_pid,
                        "reconciled": reconciled_int,
                        "memo": sp_memo,
                        "external_id": f"md:xfr:{tx_md_id}:{sp['idx']}:s",
                    }
                )
                paired_links.append((idx_a, idx_b))
            elif sid == pid:
                # Self-transfer inside same account: net impact is `p_amt + s_amt`
                net_self = round(p_amt + s_amt, 2)
                if abs(net_self) >= 0.005:
                    _append_draft(
                        {
                            "account_id": wc_pid,
                            "posted_date": posted_date,
                            "sort_tie": tx_ord,
                            "tx_type": TX_TYPE_TRANSFER,
                            "payee": sp_payee,
                            "amount": net_self,
                            "category": "transfer",
                            "ticker": "",
                            "asset_class": ASSET_CLASS_CASH,
                            "shares_delta": 0.0,
                            "price_per_share": 0.0,
                            "fee": 0.0,
                            "cost_basis_delta": 0.0,
                            "transfer_account_id": None,
                            "reconciled": reconciled_int,
                            "memo": sp_memo,
                            "external_id": f"md:selfxfr:{tx_md_id}:{sp['idx']}",
                        }
                    )
            else:
                if abs(p_amt) >= 0.005:
                    s_cat = unselected_account_category(s_name)
                    s_type = str(s_acct.get("type") or "").strip().lower() if s_acct else ""
                    s_tier = spend_tier_for_unselected_account_type(s_type)
                    if s_cat not in seeded_category_rules:
                        seeded_category_rules[s_cat] = s_tier
                    row_tx_type = infer_cash_tx_type(p_amt)
                    _append_draft(
                        {
                            "account_id": wc_pid,
                            "posted_date": posted_date,
                            "sort_tie": tx_ord,
                            "tx_type": row_tx_type,
                            "payee": sp_payee,
                            "amount": p_amt,
                            "category": s_cat,
                            "ticker": "",
                            "asset_class": ASSET_CLASS_CASH,
                            "shares_delta": 0.0,
                            "price_per_share": 0.0,
                            "fee": 0.0,
                            "cost_basis_delta": 0.0,
                            "transfer_account_id": None,
                            "reconciled": reconciled_int,
                            "memo": sp_memo,
                            "external_id": f"md:extxfr:{tx_md_id}:{sp['idx']}",
                        }
                    )

        # 2b. Investment security splits (`S_i.type == "s"` with `samt != 0`)
        trade_cash = round(sum(sp["pamt"] for sp in other_splits) / scale_p, 2)
        fee_amt = round(
            sum(abs(sp["pamt"]) for sp in other_splits if sp["splittype"] == "fee") / scale_p,
            2,
        )
        has_div_signal = (
            is_reinvest_flag
            or xfer_type == "xfrtp_dividend"
            or qif_action in ("ReinvDiv", "ReinvLg", "ReinvSh", "Div")
            or any(
                sp["splittype"] == "inc"
                or str((acct_by_id.get(sp["acctid"]) or {}).get("type") or "").strip().lower() == "i"
                for sp in other_splits
            )
        )

        if len(sec_splits_nonzero) == 1:
            sp_sec, s_acct, sec_curr = sec_splits_nonzero[0]
            sec_cid = sec_curr["id"]
            sym = sec_curr["ticker"]
            sec_name = sec_curr["name"]
            asset_cls = _infer_md_security_asset_class(sym, sec_name, s_acct)
            sh_delta = round(sp_sec["samt"] / sec_curr["scale"], 6)
            sec_split_cash = round(abs(sp_sec["pamt"]) / scale_p, 2)
            tx_payee = payee_base or sp_sec["desc"] or sec_name or sym
            tx_memo = memo_base or sp_sec["memo"]

            if sh_delta > 0.0 and trade_cash < -0.004:
                unit_price = round(max(0.0, abs(trade_cash) - fee_amt) / sh_delta, 6)
                row_type = infer_tx_type(
                    ticker=sym,
                    shares_delta=sh_delta,
                    price_per_share=unit_price,
                    amount=trade_cash,
                )
                _append_draft(
                    {
                        "account_id": wc_pid,
                        "posted_date": posted_date,
                        "sort_tie": tx_ord,
                        "tx_type": row_type,
                        "payee": tx_payee,
                        "amount": trade_cash,
                        "category": "investment",
                        "ticker": sym,
                        "asset_class": asset_cls,
                        "shares_delta": sh_delta,
                        "price_per_share": unit_price,
                        "fee": fee_amt,
                        "cost_basis_delta": abs(trade_cash),
                        "transfer_account_id": None,
                        "reconciled": reconciled_int,
                        "memo": tx_memo,
                        "external_id": f"md:sec:{tx_md_id}",
                    },
                    sec_curr_id=sec_cid,
                )
                continue

            if sh_delta > 0.0 and abs(trade_cash) <= 0.004:
                basis_add = sec_split_cash
                unit_price = round(basis_add / sh_delta, 6) if sh_delta > 0.0 and basis_add > 0.0 else 0.0
                row_type = infer_tx_type(
                    raw_action="reinvest" if has_div_signal else "",
                    ticker=sym,
                    shares_delta=sh_delta,
                    price_per_share=unit_price,
                    amount=0.0,
                )
                if row_type == TX_TYPE_REINVEST_DIV:
                    row_cat = "dividend"
                else:
                    md_cue = f"{qif_action} {tx_payee} {tx_memo}"
                    has_md_xfr = bool(
                        re.search(
                            r"\b(?:transfer|rollover|xfer|journal)\b",
                            md_cue,
                            re.IGNORECASE,
                        )
                    )
                    has_md_open = bool(re.search(r"\bopening\b", md_cue, re.IGNORECASE))
                    row_cat = "opening" if (has_md_open and not has_md_xfr) else "transfer"
                _append_draft(
                    {
                        "account_id": wc_pid,
                        "posted_date": posted_date,
                        "sort_tie": tx_ord,
                        "tx_type": row_type,
                        "payee": tx_payee,
                        "amount": 0.0,
                        "category": row_cat,
                        "ticker": sym,
                        "asset_class": asset_cls,
                        "shares_delta": sh_delta,
                        "price_per_share": unit_price,
                        "fee": 0.0,
                        "cost_basis_delta": basis_add,
                        "transfer_account_id": None,
                        "reconciled": reconciled_int,
                        "memo": tx_memo,
                        "external_id": f"md:sec:{tx_md_id}",
                    },
                    sec_curr_id=sec_cid,
                )
                continue

            if sh_delta < 0.0 and trade_cash > 0.004:
                unit_price = round((trade_cash + fee_amt) / abs(sh_delta), 6)
                row_type = infer_tx_type(
                    ticker=sym,
                    shares_delta=sh_delta,
                    price_per_share=unit_price,
                    amount=trade_cash,
                )
                _append_draft(
                    {
                        "account_id": wc_pid,
                        "posted_date": posted_date,
                        "sort_tie": tx_ord,
                        "tx_type": row_type,
                        "payee": tx_payee,
                        "amount": trade_cash,
                        "category": "investment",
                        "ticker": sym,
                        "asset_class": asset_cls,
                        "shares_delta": sh_delta,
                        "price_per_share": unit_price,
                        "fee": fee_amt,
                        "cost_basis_delta": 0.0,
                        "transfer_account_id": None,
                        "reconciled": reconciled_int,
                        "memo": tx_memo,
                        "external_id": f"md:sec:{tx_md_id}",
                    },
                    sec_curr_id=sec_cid,
                )
                continue

            if sh_delta < 0.0 and abs(trade_cash) <= 0.004:
                row_type = infer_tx_type(
                    ticker=sym,
                    shares_delta=sh_delta,
                    price_per_share=0.0,
                    amount=0.0,
                )
                _append_draft(
                    {
                        "account_id": wc_pid,
                        "posted_date": posted_date,
                        "sort_tie": tx_ord,
                        "tx_type": row_type,
                        "payee": tx_payee,
                        "amount": 0.0,
                        "category": "transfer",
                        "ticker": sym,
                        "asset_class": asset_cls,
                        "shares_delta": sh_delta,
                        "price_per_share": 0.0,
                        "fee": 0.0,
                        "cost_basis_delta": 0.0,
                        "transfer_account_id": None,
                        "reconciled": reconciled_int,
                        "memo": tx_memo,
                        "external_id": f"md:sec:{tx_md_id}",
                    },
                    sec_curr_id=sec_cid,
                )
                continue

        # Multi-security swap or mixed-sign share + residual cash transaction
        for sp_sec, s_acct, sec_curr in sec_splits_nonzero:
            sec_cid = sec_curr["id"]
            sym = sec_curr["ticker"]
            sec_name = sec_curr["name"]
            asset_cls = _infer_md_security_asset_class(sym, sec_name, s_acct)
            sh_delta = round(sp_sec["samt"] / sec_curr["scale"], 6)
            if abs(sh_delta) <= 1e-9:
                continue
            sec_split_cash = round(abs(sp_sec["pamt"]) / scale_p, 2)
            tx_payee = payee_base or sp_sec["desc"] or sec_name or sym
            tx_memo = memo_base or sp_sec["memo"]
            if sh_delta > 0.0:
                unit_price = round(sec_split_cash / sh_delta, 6) if sec_split_cash > 0.0 else 0.0
                msec_type = infer_tx_type(
                    raw_action="reinvest" if has_div_signal else "",
                    ticker=sym,
                    shares_delta=sh_delta,
                    price_per_share=unit_price,
                    amount=0.0,
                )
                _append_draft(
                    {
                        "account_id": wc_pid,
                        "posted_date": posted_date,
                        "sort_tie": tx_ord,
                        "tx_type": msec_type,
                        "payee": tx_payee,
                        "amount": 0.0,
                        "category": "dividend" if msec_type == TX_TYPE_REINVEST_DIV else "transfer",
                        "ticker": sym,
                        "asset_class": asset_cls,
                        "shares_delta": sh_delta,
                        "price_per_share": unit_price,
                        "fee": 0.0,
                        "cost_basis_delta": sec_split_cash,
                        "transfer_account_id": None,
                        "reconciled": reconciled_int,
                        "memo": tx_memo,
                        "external_id": f"md:msec:{tx_md_id}:{sp_sec['idx']}",
                    },
                    sec_curr_id=sec_cid,
                )
            else:
                msec_out_type = infer_tx_type(
                    ticker=sym,
                    shares_delta=sh_delta,
                    price_per_share=0.0,
                    amount=0.0,
                )
                _append_draft(
                    {
                        "account_id": wc_pid,
                        "posted_date": posted_date,
                        "sort_tie": tx_ord,
                        "tx_type": msec_out_type,
                        "payee": tx_payee,
                        "amount": 0.0,
                        "category": "transfer",
                        "ticker": sym,
                        "asset_class": asset_cls,
                        "shares_delta": sh_delta,
                        "price_per_share": 0.0,
                        "fee": 0.0,
                        "cost_basis_delta": 0.0,
                        "transfer_account_id": None,
                        "reconciled": reconciled_int,
                        "memo": tx_memo,
                        "external_id": f"md:msec:{tx_md_id}:{sp_sec['idx']}",
                    },
                    sec_curr_id=sec_cid,
                )

        if abs(trade_cash) >= 0.005:
            is_in = trade_cash > 0.0
            res_cat = "dividend" if (is_in and has_div_signal) else ("other_inflow" if is_in else "investment")
            _append_draft(
                {
                    "account_id": wc_pid,
                    "posted_date": posted_date,
                    "sort_tie": tx_ord,
                    "tx_type": infer_cash_tx_type(trade_cash, zero_is_cash_out=True),
                    "payee": payee_base or "Investment Cash Settlement",
                    "amount": trade_cash,
                    "category": res_cat,
                    "ticker": "",
                    "asset_class": ASSET_CLASS_CASH,
                    "shares_delta": 0.0,
                    "price_per_share": 0.0,
                    "fee": 0.0,
                    "cost_basis_delta": 0.0,
                    "transfer_account_id": None,
                    "reconciled": reconciled_int,
                    "memo": memo_base,
                    "external_id": f"md:msec-cash:{tx_md_id}",
                }
            )

    # 4. Replay chronological stock splits (`csplit`) on non-zero security holdings
    for (wc_aid, sec_cid), events in list(sec_events_by_acct_curr.items()):
        c_splits = splits_by_curr.get(sec_cid)
        if not c_splits:
            continue
        sec_curr = curr_by_id[sec_cid]
        sym = sec_curr["ticker"]
        sec_name = sec_curr["name"]
        asset_cls = _infer_md_security_asset_class(sym, sec_name)

        events_sorted = sorted(events, key=lambda e: (e[0], e[1]))
        ev_ptr = 0
        held_shares = 0.0
        for split_dt, mult, sp_id in c_splits:
            while ev_ptr < len(events_sorted) and events_sorted[ev_ptr][0] <= split_dt:
                held_shares += events_sorted[ev_ptr][2]
                ev_ptr += 1
            if abs(held_shares) > 1e-6:
                split_delta = round(held_shares * (mult - 1.0), 6)
                if abs(split_delta) > 1e-6:
                    held_shares += split_delta
                    draft_rows.append(
                        {
                            "account_id": wc_aid,
                            "posted_date": split_dt,
                            "sort_tie": 999_999_999,
                            "tx_type": infer_tx_type(
                                raw_action="stock_split",
                                ticker=sym,
                                shares_delta=split_delta,
                                amount=0.0,
                            ),
                            "payee": f"Stock Split ({mult:g}-for-1) — {sym}",
                            "amount": 0.0,
                            "category": "adjustment",
                            "ticker": sym,
                            "asset_class": asset_cls,
                            "shares_delta": split_delta,
                            "price_per_share": 0.0,
                            "fee": 0.0,
                            "cost_basis_delta": 0.0,
                            "transfer_account_id": None,
                            "reconciled": 1,
                            "memo": f"Moneydance split ({sec_name})",
                            "external_id": f"md:csplit:{wc_aid}:{sp_id}",
                        }
                    )

    # 5. Build spot price bars `(ticker, price_date, usd_price)` for referenced securities
    spot_by_ticker_date: Dict[Tuple[str, str], float] = {}
    for sec_cid in sorted(referenced_sec_curr_ids):
        sec_curr = curr_by_id.get(sec_cid)
        if not sec_curr:
            continue
        sym = sec_curr["ticker"]
        raw_snaps = list(snaps_by_curr.get(sec_cid, []))
        curr_p = float(sec_curr["spot_price"])
        if curr_p > 0.0:
            dt_spot = sec_curr["asof_dt"] if sec_curr["asof_dt"] <= today_iso else today_iso
            if not raw_snaps or dt_spot >= raw_snaps[-1][0]:
                dedup_comb = dict(raw_snaps)
                dedup_comb[dt_spot] = curr_p
                raw_snaps = sorted(dedup_comb.items(), key=lambda x: x[0])

        sp_dates = [sp_dt for sp_dt, _mult, _spid in splits_by_curr.get(sec_cid, [])]
        sanitized_snaps = sanitize_moneydance_csnap_series(
            raw_snaps,
            trade_prices=trade_prices_by_curr.get(sec_cid),
            split_dates=sp_dates,
        )
        for dt_iso, p_val in sanitized_snaps:
            spot_by_ticker_date[(sym, dt_iso)] = round(p_val, 4)

        if not sanitized_snaps and sec_cid in last_trade_price_by_curr:
            dt_fb, fallback_p = last_trade_price_by_curr[sec_cid]
            spot_by_ticker_date[(sym, dt_fb)] = round(fallback_p, 4)

    spot_prices_raw: List[Tuple[str, str, float]] = [
        (sym, dt_iso, p_val)
        for (sym, dt_iso), p_val in sorted(spot_by_ticker_date.items())
    ]

    # 6. Assign sequential integer IDs in chronological order, wire `transfer_tx_id`,
    #    and validate through `CanonicalStatementBatch`.
    batch = CanonicalStatementBatch(
        source_format="moneydance_json",
        rows=finalize_archive_canonical_drafts(
            draft_rows=draft_rows,
            draft_splits=draft_splits,
            paired_links=paired_links,
            mirror_to_parent_links=mirror_to_parent_links,
            progress_phase="moneydance_convert",
            progress_noun="Moneydance",
            dup_suffix_mode="final_id",
        ),
        spot_prices=spot_prices_raw,
    )
    return finalize_archive_backup_dict(
        batch=batch,
        last_mutation_type="moneydance_import",
        now_iso=now_iso,
        accounts_out=accounts_out,
        seeded_category_rules=seeded_category_rules,
        include_primary_portfolio=False,
        spot_prices_as_lists=False,
    )


def finalize_archive_canonical_drafts(
    *,
    draft_rows: List[Dict[str, Any]],
    draft_splits: List[Dict[str, Any]],
    paired_links: List[Tuple[int, int]],
    mirror_to_parent_links: List[Tuple[int, int]],
    progress_phase: Optional[str] = None,
    progress_noun: str = "archive",
    dup_suffix_mode: str = "final_id",
) -> List[CanonicalRegisterDraft]:
    """
    Assigns chronological sequential `source_tx_id`s, wires reciprocal `transfer_tx_id`s,
    and disambiguates duplicate SHA-256 fingerprints across archive register drafts.
    """
    order = sorted(
        range(len(draft_rows)),
        key=lambda i: (draft_rows[i]["posted_date"], draft_rows[i]["sort_tie"], i),
    )
    draft_to_final_id: Dict[int, int] = {
        d_idx: final_id for final_id, d_idx in enumerate(order, start=1)
    }

    mirror_by_draft_idx: Dict[int, int] = {}
    for idx_a, idx_b in paired_links:
        mirror_by_draft_idx[idx_a] = draft_to_final_id[idx_b]
        mirror_by_draft_idx[idx_b] = draft_to_final_id[idx_a]
    for mirror_d_idx, parent_d_idx in mirror_to_parent_links:
        mirror_by_draft_idx[mirror_d_idx] = draft_to_final_id[parent_d_idx]

    splits_by_parent_draft: Dict[int, List[Dict[str, Any]]] = {}
    for sp in draft_splits:
        splits_by_parent_draft.setdefault(int(sp["parent_draft_idx"]), []).append(sp)

    canonical_drafts: List[CanonicalRegisterDraft] = []
    seen_fps: Set[str] = set()
    dup_fp_counts: Dict[str, int] = {}
    total_out = len(order)
    fp_throttler = ProgressThrottler(every_n=500) if progress_phase else None
    next_sp_id = 1
    for final_id, d_idx in enumerate(order, start=1):
        if fp_throttler is not None and progress_phase is not None:
            fp_throttler.tick(
                final_id,
                total_out,
                lambda c, t: f"Finalizing {progress_noun} register ({c:,} of {t:,} rows)…",
                phase=progress_phase,
            )
        d = draft_rows[d_idx]
        raw_parent_splits = sorted(
            splits_by_parent_draft.get(d_idx, []),
            key=lambda sp: int(sp["split_order"]),
        )
        canonical_splits: List[CanonicalSplitDraft] = []
        for sp in raw_parent_splits:
            canonical_splits.append(
                CanonicalSplitDraft(
                    split_id=next_sp_id,
                    split_order=int(sp["split_order"]),
                    amount=round(float(sp["amount"]), 2),
                    category=str(sp["category"]),
                    memo=str(sp["memo"]),
                    transfer_account_id=sp["transfer_account_id"],
                    transfer_tx_id=(
                        draft_to_final_id[int(sp["mirror_draft_idx"])]
                        if sp["mirror_draft_idx"] is not None
                        else None
                    ),
                )
            )
            next_sp_id += 1

        tx_type_hint = str(d["tx_type"])
        rec_flag = int(d["reconciled"])
        if tx_type_hint in (TX_TYPE_OPENING_CASH, TX_TYPE_BALANCE_ADJUSTMENT, TX_TYPE_STOCK_SPLIT):
            row_entry_src = "system_adjustment"
        elif rec_flag == 1:
            row_entry_src = "downloaded"
        else:
            row_entry_src = "user_entered"

        prelim_draft = CanonicalRegisterDraft(
            source_tx_id=final_id,
            account_id=int(d["account_id"]),
            posted_date=str(d["posted_date"]),
            tx_type=tx_type_hint,
            payee=str(d["payee"]),
            amount=float(d["amount"]),
            category=str(d["category"]),
            ticker=str(d["ticker"]),
            asset_class=str(d["asset_class"]),
            shares_delta=float(d["shares_delta"]),
            price_per_share=float(d["price_per_share"]),
            fee=float(d["fee"]),
            cost_basis_delta=float(d["cost_basis_delta"]),
            transfer_account_id=d["transfer_account_id"],
            transfer_tx_id=mirror_by_draft_idx.get(d_idx),
            reconciled=bool(rec_flag),
            is_split=bool(int(d.get("is_split", 0))),
            splits=tuple(canonical_splits),
            entry_source=row_entry_src,
            memo=str(d["memo"]),
            external_id=str(d["external_id"]),
            sort_tie=int(d["sort_tie"]),
        )
        ext_id = str(prelim_draft.external_id or "")
        fp = compute_transaction_fingerprint(
            account_id=int(prelim_draft.account_id or 0),
            posted_date=prelim_draft.posted_date,
            amount=prelim_draft.amount,
            payee=prelim_draft.payee,
            external_id=ext_id,
            tx_type=str(prelim_draft.tx_type or ""),
            ticker=prelim_draft.ticker,
            shares_delta=prelim_draft.shares_delta,
        )
        if fp in seen_fps:
            if dup_suffix_mode == "counter":
                dup_n = dup_fp_counts.get(fp, 0) + 1
                dup_fp_counts[fp] = dup_n
                ext_id = f"{ext_id}:dup:{dup_n}"
            else:
                ext_id = f"{ext_id}:dup:{final_id}"
            fp = compute_transaction_fingerprint(
                account_id=int(prelim_draft.account_id or 0),
                posted_date=prelim_draft.posted_date,
                amount=prelim_draft.amount,
                payee=prelim_draft.payee,
                external_id=ext_id,
                tx_type=str(prelim_draft.tx_type or ""),
                ticker=prelim_draft.ticker,
                shares_delta=prelim_draft.shares_delta,
            )
        seen_fps.add(fp)

        canonical_drafts.append(
            CanonicalRegisterDraft(
                source_tx_id=final_id,
                account_id=prelim_draft.account_id,
                posted_date=prelim_draft.posted_date,
                tx_type=prelim_draft.tx_type,
                payee=prelim_draft.payee,
                amount=prelim_draft.amount,
                category=prelim_draft.category,
                ticker=prelim_draft.ticker,
                asset_class=prelim_draft.asset_class,
                shares_delta=prelim_draft.shares_delta,
                price_per_share=prelim_draft.price_per_share,
                fee=prelim_draft.fee,
                cost_basis_delta=prelim_draft.cost_basis_delta,
                transfer_account_id=prelim_draft.transfer_account_id,
                transfer_tx_id=prelim_draft.transfer_tx_id,
                reconciled=prelim_draft.reconciled,
                is_split=prelim_draft.is_split,
                splits=prelim_draft.splits,
                entry_source=prelim_draft.entry_source,
                memo=prelim_draft.memo,
                external_id=ext_id,
                fingerprint=fp,
                sort_tie=prelim_draft.sort_tie,
            )
        )
    return canonical_drafts


def finalize_archive_backup_dict(
    *,
    batch: CanonicalStatementBatch,
    last_mutation_type: str,
    now_iso: str,
    accounts_out: List[Dict[str, Any]],
    seeded_category_rules: Dict[str, Any],
    include_primary_portfolio: bool = False,
    spot_prices_as_lists: bool = False,
) -> Dict[str, Any]:
    """
    Serializes a validated `CanonicalStatementBatch` and archive metadata into a lossless
    `ebenezer_backup_v1` dictionary.
    """
    source_format = batch.source_format

    transactions_out: List[Dict[str, Any]] = []
    transaction_splits_out: List[Dict[str, Any]] = []
    for draft in batch.rows:
        tid = int(draft.source_tx_id or 0)
        transactions_out.append(draft.to_backup_transaction_dict(now_iso))
        for sp_draft in draft.splits:
            transaction_splits_out.append(sp_draft.to_backup_split_dict(tid))

    spot_prices_out: Any = (
        [[sym, dt_iso, p_val] for sym, dt_iso, p_val in batch.spot_prices]
        if spot_prices_as_lists
        else list(batch.spot_prices)
    )

    category_rules_out: List[Dict[str, Any]] = [
        {
            "category_key": cat_key,
            "display_name": val[1] if isinstance(val, tuple) else "",
            "flow_group": val[0] if isinstance(val, tuple) else str(val),
            "tax_group": infer_default_tax_group_for_category(
                cat_key, val[1] if isinstance(val, tuple) else ""
            ),
            "annual_max_dollars": None,
            "is_system": 0,
            "version": 1,
            "updated_at": now_iso,
        }
        for cat_key, val in sorted(seeded_category_rules.items())
    ]

    validate_security_account_types(accounts_out, transactions_out)

    tables_out: Dict[str, Any] = {
        "system_state": [
            {
                "id": 1,
                "state_revision": 1,
                "last_mutation_type": last_mutation_type,
                "last_mutation_at": now_iso,
                "last_market_poll_at": "",
                "last_projection_poll_at": now_iso,
            }
        ],
        "user_profile": [],
    }
    if include_primary_portfolio:
        tables_out["portfolios"] = [
            {
                "id": PRIMARY_PORTFOLIO_ID,
                "name": PRIMARY_PORTFOLIO_NAME,
                "is_primary": 1,
                "sort_order": 0,
                "version": 1,
                "created_at": now_iso,
                "updated_at": now_iso,
            }
        ]
    tables_out["accounts"] = accounts_out
    tables_out["transactions"] = transactions_out
    tables_out["transaction_splits"] = transaction_splits_out
    tables_out["capex_items"] = []
    tables_out["portfolio_sleeves"] = []
    if include_primary_portfolio:
        tables_out["saved_strategies"] = []
    tables_out["category_rules"] = category_rules_out

    return {
        "schema": BACKUP_SCHEMA_VERSION,
        "backup_schema_revision": CURRENT_BACKUP_SCHEMA_REVISION,
        "source_format": source_format,
        "exported_at": now_iso,
        "spot_prices": spot_prices_out,
        "tables": tables_out,
    }


def _summarize_preview_transactions(
    transactions: Sequence[Any],
    *,
    skip_superseded: bool = True,
) -> Tuple[Dict[int, float], Dict[int, int], Dict[int, Dict[str, float]]]:
    """Aggregates `(cash_by_aid, tx_cnt_by_aid, shares_by_aid_sym)` for archive/backup account previews."""
    cash_by_aid: Dict[int, float] = {}
    tx_cnt_by_aid: Dict[int, int] = {}
    shares_by_aid_sym: Dict[int, Dict[str, float]] = {}
    for tx in transactions:
        if not isinstance(tx, dict) or tx.get("account_id") is None:
            continue
        if skip_superseded and str(tx.get("reconcile_status") or "active").strip().lower() == "superseded":
            continue
        aid = int(tx["account_id"])
        cash_by_aid[aid] = cash_by_aid.get(aid, 0.0) + float(tx.get("amount") or 0.0)
        tx_cnt_by_aid[aid] = tx_cnt_by_aid.get(aid, 0) + 1
        sym = str(tx.get("ticker") or "").strip().upper()
        sh_d = float(tx.get("shares_delta") or 0.0)
        if sym and sym != "CASH" and abs(sh_d) > 1e-9:
            sec_map = shares_by_aid_sym.setdefault(aid, {})
            sec_map[sym] = sec_map.get(sym, 0.0) + sh_d
    return cash_by_aid, tx_cnt_by_aid, shares_by_aid_sym


def preview_moneydance_accounts(md_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Inspects 100% of real accounts (`b`, `c`, `v`, `l`, `a`) in a Moneydance JSON export without
    mutating SQLite, returning exact cash balances, security holding counts, transaction counts,
    and all three Moneydance visibility flags (`is_inactive`, `hide_on_hp`, `hide`).
    """
    if not is_moneydance_json_dict(md_data):
        raise ValueError("Invalid Moneydance JSON payload: missing 'all_items' array.")

    full_state = convert_moneydance_to_backup_dict(md_data, include_inactive=True)
    accounts_out = full_state["tables"]["accounts"]
    transactions_out = full_state["tables"]["transactions"]

    acct_by_id: Dict[str, Dict[str, Any]] = {}
    for it in md_data["all_items"]:
        if isinstance(it, dict) and str(it.get("obj_type") or "").strip().lower() == "acct":
            aid = str(it.get("id") or "").strip()
            if aid:
                acct_by_id[aid] = it

    real_md_accts = [
        acct
        for acct in acct_by_id.values()
        if str(acct.get("type") or "").strip().lower() in REAL_MD_ACCOUNT_TYPES
    ]
    real_md_accts.sort(key=lambda a: (str(a.get("name") or "").strip().lower(), str(a.get("id") or "")))

    cash_by_aid, tx_cnt_by_aid, shares_by_aid_sym = _summarize_preview_transactions(
        transactions_out,
        skip_superseded=False,
    )

    manifest: List[Dict[str, Any]] = []
    active_count = 0
    inactive_or_hidden_count = 0

    for md_acct, wc_acct in zip(real_md_accts, accounts_out):
        md_id = str(md_acct["id"]).strip()
        wc_id = int(wc_acct["id"])
        vis = _get_md_visibility_flags(md_acct)
        if vis["is_active_visible"]:
            active_count += 1
        else:
            inactive_or_hidden_count += 1

        sec_map = shares_by_aid_sym.get(wc_id, {})
        sec_count = sum(1 for sh in sec_map.values() if abs(sh) > 1e-6)
        manifest.append(
            {
                "md_id": md_id,
                "name": str(wc_acct["name"]),
                "inferred_type": str(wc_acct["account_type"]),
                "institution": str(wc_acct.get("institution") or ""),
                "default_owner": str(wc_acct.get("owner") or ACCOUNT_OWNER_PERSON_1),
                "cash_balance": round(cash_by_aid.get(wc_id, 0.0), 2),
                "security_count": sec_count,
                "tx_count": tx_cnt_by_aid.get(wc_id, 0),
                "is_inactive": vis["is_inactive"],
                "hide_on_hp": vis["hide_on_hp"],
                "is_hidden": vis["is_hidden"],
                "is_active_visible": vis["is_active_visible"],
                "visibility_badges": vis["visibility_badges"],
                "default_selected": vis["is_active_visible"],
                "default_is_closed": not vis["is_active_visible"],
            }
        )

    return {
        "source_format": "moneydance_json",
        "requires_account_selection": True,
        "total_account_count": len(manifest),
        "active_account_count": active_count,
        "inactive_or_hidden_count": inactive_or_hidden_count,
        "accounts": manifest,
    }


def preview_backup_import_dict(
    payload: Dict[str, Any],
    *,
    source_format: Optional[str] = None,
    requires_account_selection: Optional[bool] = None,
    md_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Previews a JSON archive (`all_items`), converted Quicken archive (`quicken_csv`),
    or Ebenezer Money `ebenezer_backup_v1` backup (`tables`) without writing to SQLite (`DRY-22`).
    """
    payload = unwrap_compressed_backup_envelope(payload)
    if is_moneydance_json_dict(payload):
        return preview_moneydance_accounts(payload)

    payload = migrate_backup_dict(payload)

    eff_source_format = source_format or str(payload.get("source_format") or "ebenezer_json")
    eff_requires_sel = (
        bool(requires_account_selection)
        if requires_account_selection is not None
        else (eff_source_format in ("moneydance_json", "quicken_csv"))
    )

    tables = payload["tables"]
    accts = tables.get("accounts") or []
    txns = tables.get("transactions") or []
    cash_by_aid, tx_cnt_by_aid, shares_by_aid_sym = _summarize_preview_transactions(
        txns,
        skip_superseded=True,
    )

    manifest: List[Dict[str, Any]] = []
    active_count = 0
    closed_count = 0

    def _parse_preview_acct_id(raw_id: Any, idx_1: int) -> Optional[int]:
        if raw_id is None:
            return None
        if isinstance(raw_id, bool):
            raise ValueError(f"Account row {idx_1} 'id' must be a positive integer.")
        if isinstance(raw_id, str):
            s_id = raw_id.strip()
            if not s_id:
                return None
            raw_id = int(s_id)
        elif isinstance(raw_id, float):
            if not math.isfinite(raw_id) or not raw_id.is_integer():
                raise ValueError(f"Account row {idx_1} 'id' must be a positive integer.")
            raw_id = int(raw_id)
        else:
            raw_id = int(raw_id)
        if raw_id <= 0:
            raise ValueError(f"Account row {idx_1} 'id' must be a positive integer.")
        return raw_id

    parsed_aid_list: List[Optional[int]] = [
        _parse_preview_acct_id(a.get("id"), i + 1) if isinstance(a, dict) else None
        for i, a in enumerate(accts)
    ]
    next_synth_aid = max((p for p in parsed_aid_list if p is not None), default=0) + 1
    for acct_idx, (a, parsed_aid) in enumerate(zip(accts, parsed_aid_list)):
        if not isinstance(a, dict):
            continue
        if parsed_aid is None:
            aid = next_synth_aid
            next_synth_aid += 1
        else:
            aid = parsed_aid
        is_closed = bool(a.get("is_closed", 0))
        if is_closed:
            closed_count += 1
        else:
            active_count += 1
        sec_map = shares_by_aid_sym.get(aid, {})
        sec_count = sum(1 for sh in sec_map.values() if abs(sh) > 1e-6)
        manifest_md_id = (
            str(md_ids[acct_idx])
            if (md_ids is not None and acct_idx < len(md_ids))
            else str(aid)
        )
        manifest.append(
            {
                "md_id": manifest_md_id,
                "name": str(a.get("name") or f"Account {aid}"),
                "inferred_type": str(a.get("account_type") or "checking"),
                "institution": str(a.get("institution") or ""),
                "default_owner": str(a.get("owner") or ACCOUNT_OWNER_PERSON_1),
                "cash_balance": round(cash_by_aid.get(aid, 0.0), 2),
                "security_count": sec_count,
                "tx_count": tx_cnt_by_aid.get(aid, 0),
                "is_inactive": is_closed,
                "hide_on_hp": False,
                "is_hidden": False,
                "is_active_visible": not is_closed,
                "visibility_badges": ["Closed"] if is_closed else [],
                "default_selected": True,
                "default_is_closed": is_closed,
            }
        )

    return {
        "source_format": eff_source_format,
        "requires_account_selection": eff_requires_sel,
        "total_account_count": len(manifest),
        "active_account_count": active_count,
        "inactive_or_hidden_count": closed_count,
        "accounts": manifest,
    }

