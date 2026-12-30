"""
Spending Category Rules, Category Consolidation & Payee Auto-Learning Repository.
"""

import logging
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from ebenezer.config import (
    ACCOUNT_TYPE_CREDIT_CARD, ACCOUNT_TYPE_LOAN, CANONICAL_SEED_CATEGORIES,
    CANONICAL_SEED_CATEGORY_MAP, FLOW_GROUP_DISCRETIONARY, FLOW_GROUP_EARNED_INCOME,
    FLOW_GROUP_ESSENTIAL, FLOW_GROUP_NON_RECURRING, FLOW_GROUP_PENSION_ANNUITY,
    FLOW_GROUP_SOCIAL_SECURITY, FLOW_GROUP_YIELD_INCOME, INCOME_CATEGORY_FLOW_GROUPS,
    INVESTMENT_ACCOUNT_TYPES, LEGACY_IMPORT_CATEGORY_ALIASES, LIABILITY_ACCOUNT_TYPES,
    RECONCILE_STATUS_ACTIVE, RECONCILE_STATUS_SUPERSEDED, SECURITY_TX_TYPES,
    SPENDING_CATEGORY_FLOW_GROUPS, SYSTEM_ONLY_CATEGORY_FLOW_GROUPS,
    TAX_GROUP_FORM_8606_NONDEDUCTIBLE_IRA, TAX_GROUP_NONE, TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT, TX_TYPE_TRANSFER, USER_EDITABLE_CATEGORY_FLOW_GROUPS,
    VALID_CATEGORY_TAX_GROUPS, get_default_db_path,
)
from ebenezer.db.connection import (
    ConflictError, bump_state_revision, compute_transaction_fingerprint,
    get_db_connection, infer_default_tax_group_for_category, init_database,
    normalize_category_key, utc_now_iso,
)
from ebenezer.text_keys import normalize_display_text, normalize_text_key
from ebenezer.tx_type_inference import infer_cash_tx_type, infer_tx_type

logger = logging.getLogger(__name__)

_SEED_DISPLAY_BY_KEY: Dict[str, str] = {
    k: disp for k, disp, _, _, _ in CANONICAL_SEED_CATEGORIES
}
CANONICAL_SYSTEM_CATEGORY_KEYS: FrozenSet[str] = frozenset(
    k for k, _, _, _, is_sys in CANONICAL_SEED_CATEGORIES if is_sys
)
CANONICAL_NON_SPEND_SEED_KEYS: FrozenSet[str] = frozenset(
    k for k, _, fg, _, _ in CANONICAL_SEED_CATEGORIES if fg not in SPENDING_CATEGORY_FLOW_GROUPS
)
_SEED_ESSENTIAL_KEYS: FrozenSet[str] = frozenset(
    k for k, _, fg, _, _ in CANONICAL_SEED_CATEGORIES if fg == FLOW_GROUP_ESSENTIAL
)
_SEED_DISCRETIONARY_KEYS: FrozenSet[str] = frozenset(
    k for k, _, fg, _, _ in CANONICAL_SEED_CATEGORIES if fg == FLOW_GROUP_DISCRETIONARY
)


def normalize_spending_or_system_category(
    raw_cat: Optional[str],
    default: str = "uncategorized",
) -> str:
    """
    Normalizes any non-empty category string via `normalize_category_key` (`MF-25`) so
    `'Fast Food'` and `'fast_food'` resolve identically across transactions, splits, and `category_rules`.
    """
    clean = str(raw_cat or "").strip()
    if not clean:
        return default
    try:
        return normalize_category_key(clean)
    except ValueError:
        return clean.lower()


def _canonicalize_matching_tx_categories_in_conn(
    conn: sqlite3.Connection,
    norm_key: str,
    now: str,
) -> int:
    """Rewrites any non-canonical `transactions.category` / `transaction_splits.category` matching `EB_NORM_CAT = norm_key`."""
    cur_tx = conn.execute(
        """
        UPDATE transactions
        SET category = ?,
            version = version + 1,
            updated_at = ?
        WHERE COALESCE(is_split, 0) = 0
          AND EB_NORM_CAT(category) = ?
          AND COALESCE(category, '') != ?
        """,
        (norm_key, now, norm_key, norm_key),
    )
    changed = int(cur_tx.rowcount or 0)
    conn.execute(
        """
        UPDATE transactions
        SET version = version + 1,
            updated_at = ?
        WHERE id IN (
            SELECT DISTINCT transaction_id
            FROM transaction_splits
            WHERE EB_NORM_CAT(category) = ?
              AND COALESCE(category, '') != ?
        )
        """,
        (now, norm_key, norm_key),
    )
    cur_sp = conn.execute(
        """
        UPDATE transaction_splits
        SET category = ?
        WHERE EB_NORM_CAT(category) = ?
          AND COALESCE(category, '') != ?
        """,
        (norm_key, norm_key, norm_key),
    )
    changed += int(cur_sp.rowcount or 0)
    conn.execute(
        """
        UPDATE payee_rules
        SET category = ?,
            version = version + 1,
            updated_at = ?
        WHERE EB_NORM_CAT(category) = ?
          AND COALESCE(category, '') != ?
        """,
        (norm_key, now, norm_key, norm_key),
    )
    return changed


def format_category_display_label(cat_key: str, display_name: Optional[str] = None) -> str:
    if display_name and str(display_name).strip():
        return str(display_name).strip()
    clean = str(cat_key or "").strip().lower()
    if clean in _SEED_DISPLAY_BY_KEY:
        return _SEED_DISPLAY_BY_KEY[clean]
    if ":" in clean:
        seg_labels = [
            " ".join(part.capitalize() for part in seg.replace("-", "_").split("_") if part)
            for seg in clean.split(":")
        ]
        seg_labels = [s for s in seg_labels if s]
        if seg_labels:
            return ": ".join(seg_labels)
    return " ".join(part.capitalize() for part in clean.replace("-", "_").split("_") if part) or "Other"


def infer_standard_expense_category_and_tier(raw_path_or_key: str) -> Tuple[Optional[str], str]:
    """
    Infers the optional standard consolidated household category key AND default spending `flow_group`
    (`'essential'` vs `'discretionary'`) from a raw or normalized hierarchical category path.
    Used both to seed initial `flow_group` during verbatim Moneydance/Quicken imports and to
    populate the user-reviewed preview table in `Manage Categories -> Consolidate Categories`.
    """
    text = str(raw_path_or_key or "").strip().lower().replace(":", " : ").replace("_", " ")
    compact = str(raw_path_or_key or "").strip().lower()
    if compact in _SEED_DISCRETIONARY_KEYS:
        return compact, FLOW_GROUP_DISCRETIONARY
    if compact in _SEED_ESSENTIAL_KEYS:
        return compact, FLOW_GROUP_ESSENTIAL

    if re.search(r"grocer|supermarket", text):
        return "groceries", "essential"
    if re.search(r"dining|restaurant|coffee|cafe|\bbar\b|takeout|fast\s*food", text):
        return "dining", "discretionary"
    if re.search(r"mortgag", text):
        return "mortgage", "essential"
    if re.search(r"\brent\b|lease", text):
        return "rent", "essential"
    if any(
        "prop" in ln and ln.find("prop") < ln.rfind("tax") for ln in text.splitlines()
    ) or re.search(r"real\s*estate\s*tax", text):
        return "property_tax", "essential"
    if re.search(r"\btax\b|taxes|\birs\b|federal|state\s*tax|medicare|fica", text):
        return "taxes", "essential"
    # Check utility / home heating gas BEFORE automotive fuel/gas so "Bills: Gas" -> utilities
    if re.search(
        r"utilit|electric|water|sewer|trash|garbage|internet|phone|mobile|cable|natural\s*gas|heating|propane",
        text,
    ) or (
        re.search(r"\bgas\b", text)
        and re.search(r"\bbills?\b|\bhome\b|\bhous|\benerg", text)
        and not re.search(r"\bauto\b|\bcar\b|\bvehicle\b|fuel|gasoline|station", text)
    ):
        return "utilities", "essential"
    if re.search(r"health|medic|doctor|physician|dent|vision|optical|pharm|prescrip|hospital", text):
        return "healthcare", "essential"
    if re.search(r"insur", text):
        return "insurance", "essential"
    if re.search(
        r"\bauto\b|automotive|\bcar\b|\bvehicle\b|fuel|gasoline|\bgas\b|transit|parking|toll|uber|lyft|transport",
        text,
    ):
        return "transportation", "essential"
    if re.search(r"\bhome\b|hous|\bhoa\b|mainten|repair|lawn|garden", text):
        return "housing", "essential"
    if re.search(r"child|daycare|tuition|school|educat|college", text):
        return "childcare", "essential"
    if re.search(r"vacat", text):
        return "vacation", "discretionary"
    if re.search(r"travel|airfare|flight|airline|hotel|lodging", text):
        return "travel", "discretionary"
    if re.search(r"entertain|movie|cinema|music|concert|sport|recreat|amusement|fitness", text):
        return "entertainment", "discretionary"
    if re.search(r"subscrip|stream|membership|newspaper|magazine|software", text):
        return "subscriptions", "discretionary"
    if re.search(r"hobb", text):
        return "hobbies", "discretionary"
    if re.search(r"\bgift", text):
        return "gifts", "discretionary"
    if re.search(r"charit|donat|philanth|tithe|nonprofit", text):
        return "charity", "discretionary"
    if re.search(r"shop|cloth|apparel|electron|furnit|merch|depart|personal\s*care|salon", text):
        return "shopping", "discretionary"
    return None, "essential"


def default_spend_tier_for_category(cat_key: str) -> str:
    _, tier = infer_standard_expense_category_and_tier(cat_key)
    return tier


def infer_default_flow_group_for_category(cat_key: str, display_name: str = "") -> str:
    """Infers default `flow_group` for newly discovered custom register categories."""
    seed = CANONICAL_SEED_CATEGORY_MAP.get(cat_key)
    if seed is not None:
        return seed[1]
    probe = f"{cat_key} {display_name}".lower().replace(":", " ").replace("_", " ")
    if re.search(r"\bsocial\s+security\b|\bssa\b|\bssdi\b", probe):
        return FLOW_GROUP_SOCIAL_SECURITY
    if re.search(r"\bpension\b|\bannuit", probe):
        return FLOW_GROUP_PENSION_ANNUITY
    if re.search(r"\bdividend\b|\byield\b", probe):
        return FLOW_GROUP_YIELD_INCOME
    if re.search(r"\b(?:rental|royalt\w*|refund|reimb\w*|windfall)\s+income\b", probe):
        return "other_inflow"
    if re.search(
        r"\b(?:salary|wages|paycheck|payroll|stipend|commission)\b|\b(?:consulting|freelance|business|self\s*employ\w*|earned)\s+income\b",
        probe,
    ):
        return FLOW_GROUP_EARNED_INCOME
    return default_spend_tier_for_category(display_name or cat_key)


def is_untouched_seed_category_rule_row(row: Mapping[str, Any]) -> bool:
    """Returns `True` iff `row` is an unmodified `version == 1` canonical starter seed row."""
    ck = normalize_spending_or_system_category(str(row.get("category_key") or ""), "")
    seed = CANONICAL_SEED_CATEGORY_MAP.get(ck)
    return bool(
        seed is not None and int(row.get("version") or 1) == 1 and row.get("annual_max_dollars") is None
        and (str(row.get("display_name") or ""), str(row.get("flow_group") or ""), str(row.get("tax_group") or "")) == (seed[0], seed[1], seed[2])
    )


def has_customized_category_rules_in_conn(conn: sqlite3.Connection) -> bool:
    """Returns `True` if any `category_rules` row was added, modified, or deleted relative to starter seeds."""
    rows = conn.execute("SELECT category_key, display_name, flow_group, tax_group, annual_max_dollars, is_system, version FROM category_rules").fetchall()
    if not rows:
        return False
    seen_keys: Set[str] = set()
    for r in rows:
        d = dict(r)
        if not is_untouched_seed_category_rule_row(d):
            return True
        seen_keys.add(normalize_spending_or_system_category(str(d["category_key"]), ""))
    return seen_keys != set(CANONICAL_SEED_CATEGORY_MAP)


def load_category_rules_map(conn: sqlite3.Connection) -> Dict[str, Dict[str, Any]]:
    """Loads all SQLite `category_rules` rows keyed by normalized `category_key`."""
    rows = conn.execute("SELECT category_key, display_name, flow_group, tax_group, annual_max_dollars, is_system, version, updated_at FROM category_rules").fetchall()
    return {
        ck: dict(r)
        for r in rows
        if (ck := normalize_spending_or_system_category(str(r["category_key"]), ""))
    }


def resolve_category_rule_entry(cat_key: str, rules_by_cat: Mapping[str, Mapping[str, Any]]) -> Mapping[str, Any]:
    """Resolves a category's SQLite `category_rules` row (falling back cleanly for unseeded raw test rows)."""
    ck = normalize_spending_or_system_category(cat_key, "uncategorized")
    rule = rules_by_cat.get(ck)
    if rule is not None:
        return rule
    seed = CANONICAL_SEED_CATEGORY_MAP.get(ck)
    if seed is not None:
        return {"category_key": ck, "display_name": seed[0], "flow_group": seed[1], "tax_group": seed[2], "annual_max_dollars": None, "is_system": 1 if seed[3] else 0}
    return {"category_key": ck, "display_name": "", "flow_group": infer_default_flow_group_for_category(ck), "tax_group": infer_default_tax_group_for_category(ck), "annual_max_dollars": None, "is_system": 0}


def ensure_register_categories_in_rules_in_conn(conn: sqlite3.Connection, raw_categories: Iterable[Optional[str]], now_iso: Optional[str] = None) -> None:
    """Idempotently creates `category_rules` rows for any newly typed or imported custom register categories."""
    cleaned = [str(c or "").strip() for c in raw_categories if str(c or "").strip()]
    if not cleaned:
        return
    now = now_iso or utc_now_iso()
    existing = {str(r["category_key"]) for r in conn.execute("SELECT category_key FROM category_rules").fetchall()}
    for raw_c in cleaned:
        try:
            ck = normalize_category_key(raw_c)
        except ValueError:
            continue
        ck = LEGACY_IMPORT_CATEGORY_ALIASES.get(ck, ck)
        if ck in existing:
            continue
        seed = CANONICAL_SEED_CATEGORY_MAP.get(ck)
        if seed is not None:
            disp, fg, tg, is_sys_b = seed
            is_sys = 1 if is_sys_b else 0
        else:
            disp = (
                normalize_display_text(raw_c)
                if (raw_c != ck and (":" in raw_c or any(ch.isupper() for ch in raw_c)))
                else ""
            )
            fg = infer_default_flow_group_for_category(ck, disp)
            tg = infer_default_tax_group_for_category(ck, disp)
            is_sys = 0
        conn.execute(
            """
            INSERT OR IGNORE INTO category_rules (
                category_key, display_name, flow_group, tax_group, annual_max_dollars, is_system, version, updated_at
            ) VALUES (?, ?, ?, ?, NULL, ?, 1, ?)
            """,
            (ck, disp, fg, tg, is_sys, now),
        )
        existing.add(ck)


def ensure_all_observed_categories_in_rules_in_conn(
    conn: sqlite3.Connection,
    now_iso: Optional[str] = None,
) -> None:
    """Ensures every distinct category across `transactions`, `transaction_splits`, and `payee_rules` has a `category_rules` row."""
    rows = conn.execute(
        """
        SELECT DISTINCT TRIM(category) AS raw_cat FROM transactions WHERE TRIM(COALESCE(category, '')) != ''
        UNION
        SELECT DISTINCT TRIM(category) AS raw_cat FROM transaction_splits WHERE TRIM(COALESCE(category, '')) != ''
        UNION
        SELECT DISTINCT TRIM(category) AS raw_cat FROM payee_rules WHERE TRIM(COALESCE(category, '')) != ''
        """
    ).fetchall()
    ensure_register_categories_in_rules_in_conn(
        conn,
        (str(r["raw_cat"]) for r in rows),
        now_iso=now_iso,
    )


def validate_editable_category_key(raw_key: str) -> str:
    norm_key = normalize_category_key(raw_key)
    if norm_key in CANONICAL_SYSTEM_CATEGORY_KEYS:
        raise ValueError(
            f"'{norm_key}' is a reserved system category and cannot be modified."
        )
    if norm_key in LEGACY_IMPORT_CATEGORY_ALIASES:
        canon_target = LEGACY_IMPORT_CATEGORY_ALIASES[norm_key]
        raise ValueError(
            f"'{norm_key}' is a legacy duplicate alias for canonical category '{canon_target}'."
        )
    return norm_key


def validate_spending_category_key(raw_key: str) -> str:
    norm_key = validate_editable_category_key(raw_key)
    if norm_key in CANONICAL_NON_SPEND_SEED_KEYS:
        raise ValueError(
            f"'{norm_key}' is a reserved system or inflow category and cannot be modified as a spending category."
        )
    return norm_key


def unselected_account_category(account_name: str) -> str:
    """
    Normalizes an unselected/counterpart account name into a spending category key,
    rewriting reserved non-spending seed keys (e.g. `Investment` -> `investment_account`).
    """
    cleaned = str(account_name or "").strip()
    try:
        cat_key = normalize_category_key(cleaned)
    except ValueError:
        return "unselected_account"
    if cat_key in CANONICAL_NON_SPEND_SEED_KEYS or cat_key in LEGACY_IMPORT_CATEGORY_ALIASES:
        return f"{cat_key}_account"
    return cat_key


def spend_tier_for_unselected_account_type(account_type: str) -> str:
    """
    Returns the default `category_rules.flow_group` for an unselected counterpart account:
      - Credit card (`'credit_card'` or `'c'`) -> `'discretionary'`
      - Loan / liability (`'loan'` or `'l'`) -> `'essential'`
      - All other account types -> `'non_recurring'`
    """
    norm = str(account_type or "").strip().lower()
    if norm in (ACCOUNT_TYPE_CREDIT_CARD, "c"):
        return FLOW_GROUP_DISCRETIONARY
    if norm in (ACCOUNT_TYPE_LOAN, "l"):
        return FLOW_GROUP_ESSENTIAL
    return FLOW_GROUP_NON_RECURRING


_GENERIC_OR_DIRECTIONAL_TRANSFER_PAYEE_RE = re.compile(
    r"^(?:account )?transfer(?: ?(?:->|<-|—|–|-|→|←|:) ?\S[^\r\n]*| (?:to|from) \S[^\r\n]*)?$",
    re.IGNORECASE,
)
_DIRECTIONAL_TRANSFER_SUFFIX_RE = re.compile(
    r"(?:\btransfer (?:to|from) \S|(?:->|<-|→|←) ?\S)",
    re.IGNORECASE,
)


def normalize_transfer_mirror_payee(
    raw_payee: Optional[str],
    src_account_name: Optional[str],
) -> str:
    """
    Returns a neutral mirror-leg payee (`'Transfer — <src_account_name>'`) whenever
    `raw_payee` is blank, generic (`'Transfer'`, `'Account Transfer'`), or directional
    (`'Transfer -> X'`, `'Transfer to X'`, `'Quarterly Bridge Transfer to Checking'`),
    while preserving non-directional custom labels (e.g. `'2026 RMD Distribution'`).
    """
    clean_payee = " ".join(str(raw_payee or "").strip().split())
    clean_src = " ".join(str(src_account_name or "").strip().split())
    neutral = f"Transfer — {clean_src}" if clean_src else "Transfer"
    if not clean_payee:
        return neutral
    if _GENERIC_OR_DIRECTIONAL_TRANSFER_PAYEE_RE.match(clean_payee):
        return neutral
    if _DIRECTIONAL_TRANSFER_SUFFIX_RE.search(clean_payee):
        return neutral
    return clean_payee


def list_category_rules(db_path: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    with get_db_connection(db_path=db_path, write=False) as conn:
        rows = conn.execute(
            "SELECT * FROM category_rules ORDER BY category_key ASC"
        ).fetchall()
        return [dict(r) for r in rows]


def _validate_user_flow_group(raw_fg: Any) -> str:
    norm_fg = str(raw_fg or "").strip().lower()
    if norm_fg not in USER_EDITABLE_CATEGORY_FLOW_GROUPS:
        raise ValueError(
            f"Invalid flow_group '{raw_fg}'. Expected one of {sorted(USER_EDITABLE_CATEGORY_FLOW_GROUPS)}."
        )
    return norm_fg


def _validate_user_tax_group(raw_tg: Any, *, category_key: str) -> str:
    norm_tg = str(raw_tg or "").strip().lower()
    if norm_tg not in VALID_CATEGORY_TAX_GROUPS:
        raise ValueError(
            f"Invalid tax_group '{raw_tg}'. Expected one of {sorted(VALID_CATEGORY_TAX_GROUPS)}."
        )
    if norm_tg == TAX_GROUP_FORM_8606_NONDEDUCTIBLE_IRA and category_key != "nondeductible_ira_contribution":
        raise ValueError(
            f"tax_group '{TAX_GROUP_FORM_8606_NONDEDUCTIBLE_IRA}' is reserved for 'nondeductible_ira_contribution'."
        )
    return norm_tg


def _validate_annual_max_dollars(raw_max: Any, *, flow_group: str, explicit_non_null_check: bool = True) -> Optional[float]:
    if raw_max is None:
        return None
    val = float(raw_max)
    if val < 0.0:
        raise ValueError("annual_max_dollars must be non-negative or null.")
    if flow_group not in SPENDING_CATEGORY_FLOW_GROUPS:
        if explicit_non_null_check:
            raise ValueError("annual_max_dollars is only allowed on spending flow groups.")
        return None
    return round(val, 2)


def _write_category_rule_in_conn(
    conn: sqlite3.Connection,
    *,
    target_key: str,
    flow_group: str,
    tax_group: str,
    annual_max_dollars: Optional[float],
    now_iso: str,
    existing_key: Optional[str] = None,
    display_name: Optional[str] = None,
) -> None:
    if existing_key is not None:
        if display_name is not None:
            conn.execute(
                "UPDATE category_rules SET category_key = ?, display_name = ?, flow_group = ?, tax_group = ?, annual_max_dollars = ?, version = version + 1, updated_at = ? WHERE category_key = ?",
                (target_key, display_name, flow_group, tax_group, annual_max_dollars, now_iso, existing_key),
            )
        else:
            conn.execute(
                "UPDATE category_rules SET flow_group = ?, tax_group = ?, annual_max_dollars = ?, version = version + 1, updated_at = ? WHERE category_key = ?",
                (flow_group, tax_group, annual_max_dollars, now_iso, existing_key),
            )
    else:
        conn.execute(
            "INSERT INTO category_rules (category_key, display_name, flow_group, tax_group, annual_max_dollars, is_system, version, updated_at) VALUES (?, ?, ?, ?, ?, 0, 1, ?)",
            (target_key, display_name or "", flow_group, tax_group, annual_max_dollars, now_iso),
        )


def _count_active_category_usages_in_conn(
    conn: sqlite3.Connection,
    cat_key: str,
) -> Tuple[int, int]:
    flat_tx_cnt = int(
        conn.execute(
            "SELECT COUNT(*) AS c FROM transactions WHERE COALESCE(is_split, 0) = 0 AND EB_NORM_CAT(category) = ?",
            (cat_key,),
        ).fetchone()["c"]
    )
    split_cnt = int(
        conn.execute(
            "SELECT COUNT(*) AS c FROM transaction_splits WHERE EB_NORM_CAT(category) = ?",
            (cat_key,),
        ).fetchone()["c"]
    )
    return flat_tx_cnt, split_cnt


def _reassign_category_key_in_conn(
    conn: sqlite3.Connection,
    *,
    old_key: str,
    new_key: str,
    flat_tx_cnt: int,
    split_cnt: int,
    now_iso: str,
) -> int:
    reassigned = 0
    if flat_tx_cnt > 0:
        cur_tx = conn.execute(
            """
            UPDATE transactions
            SET category = ?,
                version = version + 1,
                updated_at = ?
            WHERE COALESCE(is_split, 0) = 0 AND EB_NORM_CAT(category) = ?
            """,
            (new_key, now_iso, old_key),
        )
        reassigned += int(cur_tx.rowcount)
    if split_cnt > 0:
        conn.execute(
            """
            UPDATE transactions
            SET version = version + 1,
                updated_at = ?
            WHERE id IN (
                SELECT DISTINCT transaction_id
                FROM transaction_splits
                WHERE EB_NORM_CAT(category) = ?
            )
            """,
            (now_iso, old_key),
        )
        cur_sp = conn.execute(
            """
            UPDATE transaction_splits
            SET category = ?
            WHERE EB_NORM_CAT(category) = ?
            """,
            (new_key, old_key),
        )
        reassigned += int(cur_sp.rowcount)
    return reassigned


def count_active_cash_category_usages_in_conn(
    conn: sqlite3.Connection,
) -> Tuple[Dict[str, int], Dict[str, float], Dict[str, str]]:
    """
    Aggregates `(counts_by_cat, gross_out_by_cat, raw_label_by_cat)` across active
    (`reconcile_status != 'superseded'`) non-split cash `transactions` and non-transfer
    `transaction_splits` lines (`tx_type IN ('cash_in', 'cash_out')`), excluding non-spending categories.
    """
    flat_rows = conn.execute(
        """
        SELECT EB_NORM_CAT(category) AS cat,
               MAX(TRIM(category)) AS raw_label,
               COUNT(*) AS cnt,
               SUM(CASE WHEN amount < 0 THEN -amount ELSE 0.0 END) AS gross_out
        FROM transactions
        WHERE COALESCE(is_split, 0) = 0
          AND COALESCE(reconcile_status, 'active') != 'superseded'
          AND tx_type IN (?, ?)
        GROUP BY EB_NORM_CAT(category)
        """,
        (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT),
    ).fetchall()
    split_rows = conn.execute(
        """
        SELECT EB_NORM_CAT(ts.category) AS cat,
               MAX(TRIM(ts.category)) AS raw_label,
               COUNT(*) AS cnt,
               SUM(CASE WHEN ts.amount < 0 THEN -ts.amount ELSE 0.0 END) AS gross_out
        FROM transaction_splits ts
        JOIN transactions t ON t.id = ts.transaction_id
        WHERE COALESCE(t.is_split, 0) = 1
          AND COALESCE(t.reconcile_status, 'active') != 'superseded'
          AND t.tx_type IN (?, ?)
          AND ts.transfer_account_id IS NULL
        GROUP BY EB_NORM_CAT(ts.category)
        """,
        (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT),
    ).fetchall()

    non_spend_keys = {
        normalize_spending_or_system_category(str(r["category_key"]), "")
        for r in conn.execute(
            "SELECT category_key, flow_group FROM category_rules WHERE flow_group NOT IN ('essential', 'discretionary', 'non_recurring')"
        ).fetchall()
    } | set(CANONICAL_NON_SPEND_SEED_KEYS)

    counts_by_cat: Dict[str, int] = {}
    spend_by_cat: Dict[str, float] = {}
    raw_lbl_by_cat: Dict[str, str] = {}
    for row in [*flat_rows, *split_rows]:
        ck = str(row["cat"] or "").strip().lower()
        if not ck or ck in non_spend_keys:
            continue
        counts_by_cat[ck] = counts_by_cat.get(ck, 0) + int(row["cnt"] or 0)
        spend_by_cat[ck] = spend_by_cat.get(ck, 0.0) + float(row["gross_out"] or 0.0)
        rl = str(row["raw_label"] or "").strip()
        if rl and rl.lower() != ck and ck not in raw_lbl_by_cat:
            raw_lbl_by_cat[ck] = rl
    return counts_by_cat, spend_by_cat, raw_lbl_by_cat


def create_category_rule(
    category_key: str,
    flow_group: str = FLOW_GROUP_ESSENTIAL,
    annual_max_dollars: Optional[float] = None,
    display_name: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
    *,
    tax_group: Optional[str] = None,
) -> Dict[str, Any]:
    norm_key = validate_editable_category_key(category_key)
    eff_display = str(display_name or "").strip() or (
        str(category_key).strip() if ":" in str(category_key) else ""
    )
    norm_fg = _validate_user_flow_group(flow_group)
    norm_tg = (
        _validate_user_tax_group(tax_group, category_key=norm_key)
        if tax_group is not None and str(tax_group).strip() != ""
        else infer_default_tax_group_for_category(norm_key, eff_display)
    )
    norm_max = _validate_annual_max_dollars(annual_max_dollars, flow_group=norm_fg)

    now = utc_now_iso()
    with get_db_connection(db_path=db_path, write=True) as conn:
        existing = conn.execute(
            "SELECT category_key FROM category_rules WHERE category_key = ?",
            (norm_key,),
        ).fetchone()
        if existing is not None:
            raise ValueError(f"Category '{norm_key}' already exists.")
        _write_category_rule_in_conn(
            conn,
            target_key=norm_key,
            flow_group=norm_fg,
            tax_group=norm_tg,
            annual_max_dollars=norm_max,
            now_iso=now,
            display_name=eff_display,
        )
        _canonicalize_matching_tx_categories_in_conn(conn, norm_key, now)
        bump_state_revision("create_category_rule", conn=conn)
        out = conn.execute(
            "SELECT * FROM category_rules WHERE category_key = ?",
            (norm_key,),
        ).fetchone()
        return dict(out)


def update_category_rule(
    category_key: str,
    updates: Dict[str, Any],
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    old_key = validate_editable_category_key(category_key)
    has_rename = "new_category_key" in updates and updates["new_category_key"] is not None
    raw_new_key = str(updates["new_category_key"]) if has_rename else ""
    new_key = (
        validate_editable_category_key(raw_new_key)
        if has_rename
        else old_key
    )
    has_display_name = "display_name" in updates and updates["display_name"] is not None
    explicit_display = str(updates["display_name"]).strip() if has_display_name else ""

    has_fg = "flow_group" in updates and updates["flow_group"] is not None
    next_fg = _validate_user_flow_group(updates["flow_group"]) if has_fg else ""

    has_tg = "tax_group" in updates and updates["tax_group"] is not None
    next_tg = _validate_user_tax_group(updates["tax_group"], category_key=new_key) if has_tg else ""

    has_max = "annual_max_dollars" in updates

    now = utc_now_iso()
    with get_db_connection(db_path=db_path, write=True) as conn:
        curr = conn.execute(
            "SELECT * FROM category_rules WHERE category_key = ?",
            (old_key,),
        ).fetchone()
        if curr is not None and int(curr["is_system"] or 0) == 1:
            raise ValueError(f"'{old_key}' is a reserved system category and cannot be modified.")
        flat_tx_cnt, split_cnt = _count_active_category_usages_in_conn(conn, old_key)
        tx_cnt = flat_tx_cnt + split_cnt

        if curr is not None:
            if expected_version is not None and int(curr["version"]) != int(expected_version):
                raise ConflictError(
                    f"Version conflict on category_rules '{old_key}': expected {expected_version}, found {curr['version']}"
                )
            eff_fg = next_fg if has_fg else str(curr["flow_group"])
            eff_tg = next_tg if has_tg else str(curr["tax_group"] or TAX_GROUP_NONE)
            eff_max = (
                _validate_annual_max_dollars(updates["annual_max_dollars"], flow_group=eff_fg)
                if has_max
                else _validate_annual_max_dollars(
                    curr["annual_max_dollars"],
                    flow_group=eff_fg,
                    explicit_non_null_check=False,
                )
            )
        else:
            if expected_version is not None and int(expected_version) != 0:
                raise ConflictError(
                    f"Version conflict on category_rules '{old_key}': row does not exist yet (expected_version={expected_version})."
                )
            if has_rename and new_key != old_key and tx_cnt == 0 and old_key not in CANONICAL_SEED_CATEGORY_MAP:
                raise ValueError(f"Category '{old_key}' not found.")
            eff_fg = next_fg if has_fg else infer_default_flow_group_for_category(old_key)
            eff_tg = next_tg if has_tg else infer_default_tax_group_for_category(new_key, explicit_display)
            eff_max = (
                _validate_annual_max_dollars(updates["annual_max_dollars"], flow_group=eff_fg)
                if has_max
                else None
            )

        reassigned = 0
        if new_key != old_key:
            dup_rule = conn.execute(
                "SELECT 1 FROM category_rules WHERE category_key = ?",
                (new_key,),
            ).fetchone()
            if dup_rule is not None:
                raise ValueError(
                    f"Category '{new_key}' already exists. Delete '{old_key}' and reassign instead."
                )
            dup_flat, dup_split = _count_active_category_usages_in_conn(conn, new_key)
            if dup_flat + dup_split > 0:
                raise ValueError(
                    f"Category '{new_key}' already has register entries. Delete '{old_key}' and reassign instead."
                )
            reassigned += _reassign_category_key_in_conn(
                conn,
                old_key=old_key,
                new_key=new_key,
                flat_tx_cnt=flat_tx_cnt,
                split_cnt=split_cnt,
                now_iso=now,
            )
            renamed_display = (
                explicit_display
                if has_display_name
                else (raw_new_key.strip() if ":" in raw_new_key else "")
            )
            _write_category_rule_in_conn(
                conn,
                target_key=new_key,
                flow_group=eff_fg,
                tax_group=eff_tg,
                annual_max_dollars=eff_max,
                now_iso=now,
                existing_key=old_key if curr is not None else None,
                display_name=renamed_display,
            )
            conn.execute(
                """
                UPDATE payee_rules
                SET category = ?,
                    version = version + 1,
                    updated_at = ?
                WHERE EB_NORM_CAT(category) = ?
                """,
                (new_key, now, old_key),
            )
        else:
            eff_display = (
                explicit_display
                if has_display_name
                else (str(curr["display_name"] or "") if curr is not None else "")
            )
            _write_category_rule_in_conn(
                conn,
                target_key=old_key,
                flow_group=eff_fg,
                tax_group=eff_tg,
                annual_max_dollars=eff_max,
                now_iso=now,
                existing_key=old_key if curr is not None else None,
                display_name=eff_display,
            )
            reassigned += _canonicalize_matching_tx_categories_in_conn(conn, old_key, now)
        bump_state_revision("update_category_rule", conn=conn)
        out = conn.execute(
            "SELECT * FROM category_rules WHERE category_key = ?",
            (new_key,),
        ).fetchone()
        res = dict(out)
        res["reassigned_transactions"] = reassigned
        return res


def delete_category_rule(
    category_key: str,
    reassign_to: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
    *,
    expected_version: Optional[int] = None,
) -> Dict[str, Any]:
    old_key = validate_editable_category_key(category_key)
    target_key: Optional[str] = None
    if reassign_to is not None and str(reassign_to).strip():
        target_key = normalize_category_key(reassign_to)
        if target_key in LEGACY_IMPORT_CATEGORY_ALIASES:
            raise ValueError(
                f"Replacement category '{target_key}' is a legacy alias; use '{LEGACY_IMPORT_CATEGORY_ALIASES[target_key]}'."
            )
        if target_key == old_key:
            raise ValueError("Replacement category (reassign_to) must differ from the deleted category.")

    now = utc_now_iso()
    with get_db_connection(db_path=db_path, write=True) as conn:
        curr = conn.execute(
            "SELECT * FROM category_rules WHERE category_key = ?",
            (old_key,),
        ).fetchone()
        if curr is not None and int(curr["is_system"] or 0) == 1:
            raise ValueError(f"'{old_key}' is a protected system category and cannot be deleted.")
        if expected_version is not None:
            if curr is not None and int(curr["version"]) != int(expected_version):
                raise ConflictError(
                    f"Version conflict on category_rules '{old_key}': expected {expected_version}, found {curr['version']}"
                )
            if curr is None and int(expected_version) != 0:
                raise ConflictError(
                    f"Version conflict on category_rules '{old_key}': row does not exist (expected_version={expected_version})."
                )
        old_fg = (
            str(curr["flow_group"])
            if curr is not None
            else infer_default_flow_group_for_category(old_key)
        )
        if target_key is not None:
            tgt_row = conn.execute(
                "SELECT flow_group, is_system FROM category_rules WHERE category_key = ?",
                (target_key,),
            ).fetchone()
            tgt_fg = (
                str(tgt_row["flow_group"])
                if tgt_row is not None
                else infer_default_flow_group_for_category(target_key)
            )
            if tgt_fg in SYSTEM_ONLY_CATEGORY_FLOW_GROUPS:
                raise ValueError(
                    f"Replacement category '{target_key}' is a system category and cannot be used as reassign_to."
                )
            old_is_spend = old_fg in SPENDING_CATEGORY_FLOW_GROUPS
            tgt_is_spend = tgt_fg in SPENDING_CATEGORY_FLOW_GROUPS
            if old_is_spend != tgt_is_spend:
                raise ValueError(
                    f"Cannot reassign {'spending' if old_is_spend else 'income'} category '{old_key}' "
                    f"to {'spending' if tgt_is_spend else 'income'} category '{target_key}'."
                )
            if tgt_row is None:
                ensure_register_categories_in_rules_in_conn(conn, [target_key], now_iso=now)
        flat_tx_cnt, split_cnt = _count_active_category_usages_in_conn(conn, old_key)
        tx_cnt = flat_tx_cnt + split_cnt
        payee_rule_cnt = int(
            conn.execute(
                "SELECT COUNT(*) AS c FROM payee_rules WHERE EB_NORM_CAT(category) = ?",
                (old_key,),
            ).fetchone()["c"]
        )
        if curr is None and tx_cnt == 0 and payee_rule_cnt == 0:
            return {
                "deleted": False,
                "category_key": old_key,
                "reassign_to": target_key,
                "reassigned_transactions": 0,
            }
        if tx_cnt > 0 and not target_key:
            raise ValueError(
                f"Category '{old_key}' is used by {tx_cnt} transaction(s); provide 'reassign_to' before deleting."
            )

        reassigned = 0
        if tx_cnt > 0 and target_key:
            reassigned += _reassign_category_key_in_conn(
                conn,
                old_key=old_key,
                new_key=target_key,
                flat_tx_cnt=flat_tx_cnt,
                split_cnt=split_cnt,
                now_iso=now,
            )

        if target_key:
            conn.execute(
                """
                UPDATE payee_rules
                SET category = ?,
                    version = version + 1,
                    updated_at = ?
                WHERE EB_NORM_CAT(category) = ?
                """,
                (target_key, now, old_key),
            )
        else:
            conn.execute(
                "DELETE FROM payee_rules WHERE EB_NORM_CAT(category) = ?",
                (old_key,),
            )

        conn.execute("DELETE FROM category_rules WHERE category_key = ?", (old_key,))
        bump_state_revision("delete_category_rule", conn=conn)
        return {
            "deleted": True,
            "category_key": old_key,
            "reassign_to": target_key,
            "reassigned_transactions": reassigned,
        }


def upsert_category_rule(
    category_key: str,
    flow_group: str = FLOW_GROUP_ESSENTIAL,
    annual_max_dollars: Optional[float] = None,
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
    *,
    tax_group: Optional[str] = None,
    display_name: Optional[str] = None,
) -> Dict[str, Any]:
    norm_key = validate_editable_category_key(category_key)
    norm_fg = _validate_user_flow_group(flow_group)
    norm_max = _validate_annual_max_dollars(annual_max_dollars, flow_group=norm_fg)
    has_explicit_tg = tax_group is not None and str(tax_group).strip() != ""
    explicit_tg = (
        _validate_user_tax_group(tax_group, category_key=norm_key)
        if has_explicit_tg
        else ""
    )

    now = utc_now_iso()
    with get_db_connection(db_path=db_path, write=True) as conn:
        curr = conn.execute(
            "SELECT * FROM category_rules WHERE category_key = ?",
            (norm_key,),
        ).fetchone()
        if curr is not None:
            if int(curr["is_system"] or 0) == 1:
                raise ValueError(f"'{norm_key}' is a reserved system category and cannot be modified.")
            if expected_version is not None and int(curr["version"]) != int(expected_version):
                raise ConflictError(
                    f"Version conflict on category_rules '{norm_key}': expected {expected_version}, found {curr['version']}"
                )
            eff_tg = explicit_tg if has_explicit_tg else str(curr["tax_group"] or TAX_GROUP_NONE)
        else:
            if expected_version is not None and int(expected_version) != 0:
                raise ConflictError(
                    f"Version conflict on category_rules '{norm_key}': row does not exist yet (expected_version={expected_version})."
                )
            eff_tg = (
                explicit_tg
                if has_explicit_tg
                else infer_default_tax_group_for_category(norm_key, str(display_name or ""))
            )
        _write_category_rule_in_conn(
            conn,
            target_key=norm_key,
            flow_group=norm_fg,
            tax_group=eff_tg,
            annual_max_dollars=norm_max,
            now_iso=now,
            existing_key=norm_key if curr is not None else None,
            display_name=str(display_name).strip() if display_name is not None else None,
        )
        _canonicalize_matching_tx_categories_in_conn(conn, norm_key, now)
        bump_state_revision("upsert_category_rule", conn=conn)
        out = conn.execute(
            "SELECT * FROM category_rules WHERE category_key = ?",
            (norm_key,),
        ).fetchone()
        return dict(out)


def preview_category_consolidation(
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Scans distinct spending categories in `transactions`, `transaction_splits`, and `category_rules`
    without mutating SQLite, returning user-reviewable consolidation suggestions into standard
    household spending buckets.
    """
    standard_spending_keys = sorted(
        (
            (k, disp)
            for k, disp, fg, _, _ in CANONICAL_SEED_CATEGORIES
            if fg in SPENDING_CATEGORY_FLOW_GROUPS
            and k not in ("essential", "discretionary", "uncategorized")
        ),
        key=lambda x: x[1],
    )
    standard_targets = [
        {"key": k, "label": lbl, "default_tier": default_spend_tier_for_category(k)}
        for k, lbl in standard_spending_keys
    ]
    standard_key_set = {
        k for k, _, fg, _, _ in CANONICAL_SEED_CATEGORIES if fg in SPENDING_CATEGORY_FLOW_GROUPS
    }

    with get_db_connection(db_path=db_path, write=False) as conn:
        rule_rows = conn.execute("SELECT * FROM category_rules").fetchall()
        rules_by_key = {
            normalize_spending_or_system_category(str(r["category_key"]), ""): dict(r)
            for r in rule_rows
        }
        counts_by_cat, spend_by_cat, raw_lbl_by_cat = count_active_cash_category_usages_in_conn(conn)

    all_candidates = sorted(set(counts_by_cat.keys()) | set(rules_by_key.keys()))
    suggestions: List[Dict[str, Any]] = []
    already_standard_count = 0

    for ck in all_candidates:
        rule = rules_by_key.get(ck)
        if ck in CANONICAL_NON_SPEND_SEED_KEYS:
            continue
        if rule is not None and (
            int(rule.get("is_system") or 0) == 1
            or str(rule.get("flow_group") or "") not in SPENDING_CATEGORY_FLOW_GROUPS
        ):
            continue
        if ck in standard_key_set:
            already_standard_count += 1
            continue
        disp = format_category_display_label(ck, (rule or {}).get("display_name") or raw_lbl_by_cat.get(ck))
        suggested_target, suggested_tier = infer_standard_expense_category_and_tier(disp or ck)
        if suggested_target is None or suggested_target == ck:
            # No confident standard keyword match — leave unchecked by default unless user picks one
            eff_target = ""
            eff_target_lbl = ""
            default_checked = False
        else:
            eff_target = suggested_target
            eff_target_lbl = format_category_display_label(suggested_target)
            default_checked = True
        cur_tier = str(rule["flow_group"]) if rule else suggested_tier
        if cur_tier == FLOW_GROUP_NON_RECURRING:
            # Never auto-consolidate unselected account categories marked 'non_recurring'
            default_checked = False
        suggestions.append(
            {
                "source_key": ck,
                "source_label": disp,
                "current_tier": cur_tier,
                "tx_count": counts_by_cat.get(ck, 0),
                "total_spend": round(spend_by_cat.get(ck, 0.0), 2),
                "suggested_target_key": eff_target,
                "suggested_target_label": eff_target_lbl,
                "suggested_tier": suggested_tier,
                "default_selected": default_checked,
            }
        )

    suggestions.sort(key=lambda s: (not s["default_selected"], -float(s["total_spend"]), s["source_label"]))
    return {
        "suggestions": suggestions,
        "standard_targets": standard_targets,
        "already_standard_count": already_standard_count,
        "candidate_count": len(suggestions),
    }


def apply_category_consolidation(
    mappings: List[Dict[str, str]],
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Atomically rewrites approved `(source_key -> target_key)` spending categories across
    `transactions`, `transaction_splits`, and `category_rules` under `DB_WRITE_LOCK` with a
    single `state_revision` bump.
    """
    if not isinstance(mappings, list) or not mappings:
        raise ValueError("Provide at least one category mapping to consolidate.")

    validated_pairs: List[Tuple[str, str]] = []
    seen_sources: Set[str] = set()
    for item in mappings:
        if not isinstance(item, dict):
            raise ValueError("Each category consolidation mapping must be an object.")
        src = validate_spending_category_key(str(item.get("source_key") or ""))
        tgt = validate_spending_category_key(str(item.get("target_key") or ""))
        if src == tgt:
            continue
        if src in seen_sources:
            raise ValueError(f"Duplicate source_key '{src}' in consolidation request.")
        seen_sources.add(src)
        validated_pairs.append((src, tgt))

    if not validated_pairs:
        return {"consolidated_categories": 0, "updated_transactions": 0, "updated_splits": 0}

    now = utc_now_iso()
    updated_tx = 0
    updated_splits = 0

    with get_db_connection(db_path=db_path, write=True) as conn:
        for src, tgt in validated_pairs:
            src_rule = conn.execute(
                "SELECT * FROM category_rules WHERE category_key = ?",
                (src,),
            ).fetchone()
            tgt_rule = conn.execute(
                "SELECT * FROM category_rules WHERE category_key = ?",
                (tgt,),
            ).fetchone()

            cur_tx = conn.execute(
                "UPDATE transactions SET category = ?, version = version + 1, updated_at = ? "
                "WHERE COALESCE(is_split, 0) = 0 AND COALESCE(reconcile_status, 'active') != 'superseded' "
                "AND tx_type IN (?, ?) AND EB_NORM_CAT(category) = ?",
                (tgt, now, TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT, src),
            )
            updated_tx += int(cur_tx.rowcount)
            conn.execute(
                "UPDATE transactions SET category = ?, version = version + 1, updated_at = ? "
                "WHERE COALESCE(is_split, 0) = 0 AND COALESCE(reconcile_status, 'active') = 'superseded' "
                "AND tx_type IN (?, ?) AND EB_NORM_CAT(category) = ?",
                (tgt, now, TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT, src),
            )
            conn.execute(
                "UPDATE transactions SET version = version + 1, updated_at = ? "
                "WHERE COALESCE(is_split, 0) = 1 AND tx_type IN (?, ?) AND id IN ("
                "SELECT DISTINCT transaction_id FROM transaction_splits WHERE transfer_account_id IS NULL AND EB_NORM_CAT(category) = ?)",
                (now, TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT, src),
            )
            cur_sp = conn.execute(
                "UPDATE transaction_splits SET category = ? WHERE transfer_account_id IS NULL AND EB_NORM_CAT(category) = ? "
                "AND transaction_id IN (SELECT id FROM transactions WHERE COALESCE(is_split, 0) = 1 "
                "AND COALESCE(reconcile_status, 'active') != 'superseded' AND tx_type IN (?, ?))",
                (tgt, src, TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT),
            )
            updated_splits += int(cur_sp.rowcount)
            conn.execute(
                "UPDATE transaction_splits SET category = ? WHERE transfer_account_id IS NULL AND EB_NORM_CAT(category) = ? "
                "AND transaction_id IN (SELECT id FROM transactions WHERE COALESCE(is_split, 0) = 1 "
                "AND COALESCE(reconcile_status, 'active') = 'superseded' AND tx_type IN (?, ?))",
                (tgt, src, TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT),
            )

            if tgt_rule is None:
                seed_tgt = CANONICAL_SEED_CATEGORY_MAP.get(tgt)
                if seed_tgt is not None and seed_tgt[1] in SPENDING_CATEGORY_FLOW_GROUPS:
                    eff_fg = seed_tgt[1]
                    eff_tg = seed_tgt[2]
                    eff_disp = seed_tgt[0]
                    eff_max = None
                else:
                    eff_fg = (
                        str(src_rule["flow_group"])
                        if (src_rule is not None and str(src_rule["flow_group"]) in SPENDING_CATEGORY_FLOW_GROUPS)
                        else default_spend_tier_for_category(tgt)
                    )
                    eff_tg = (
                        str(src_rule["tax_group"])
                        if (src_rule is not None and str(src_rule["tax_group"] or "") in VALID_CATEGORY_TAX_GROUPS)
                        else infer_default_tax_group_for_category(tgt)
                    )
                    eff_disp = ""
                    eff_max = src_rule["annual_max_dollars"] if src_rule is not None else None
                _write_category_rule_in_conn(
                    conn,
                    target_key=tgt,
                    flow_group=eff_fg,
                    tax_group=eff_tg,
                    annual_max_dollars=eff_max,
                    now_iso=now,
                    display_name=eff_disp,
                )
            if src_rule is not None:
                conn.execute("DELETE FROM category_rules WHERE category_key = ?", (src,))

            conn.execute(
                """
                UPDATE payee_rules
                SET category = ?,
                    version = version + 1,
                    updated_at = ?
                WHERE EB_NORM_CAT(category) = ?
                """,
                (tgt, now, src),
            )

        bump_state_revision("consolidate_categories", conn=conn)

    return {
        "consolidated_categories": len(validated_pairs),
        "updated_transactions": updated_tx,
        "updated_splits": updated_splits,
    }


VALID_PAYEE_MATCH_MODES = frozenset({"exact", "contains"})
VALID_PAYEE_RULE_SOURCES = frozenset({"learned", "manual"})
_GENERIC_NON_LEARNABLE_PAYEES = frozenset(
    {
        "cash entry",
        "opening balance",
        "opening cash balance",
        "statement balance adjustment",
        "account transfer",
        "transfer",
        "unknown",
        "unknown payee",
        "simplefin entry",
        "ofx entry",
        "split",
    }
)
_NON_ASSIGNABLE_PAYEE_RULE_CATEGORIES = frozenset(
    {
        "opening",
        "adjustment",
        "split",
        "transfer",
        "capex",
        "uncategorized",
    }
)
_PAYEE_CARD_PREFIX_RE = re.compile(
    r"^(?:"
    r"pos\s+(?:debit|purchase|wd|withdrawal)\s*[-:*]*\s*|"
    r"debit\s+card\s+purchase\s*[-:*]*\s*|"
    r"visa\s+purchase\s*[-:*]*\s*|"
    r"checkcard\s+\d*\s*|"
    r"ach(?:\s+(?:debit|credit|pmt|payment|electronic|web|ppd|ccd))+\s*[-:*]*\s*|"
    r"sq\s*\*\s*|tst\s*\*\s*|sp\s*\*\s*|pp\s*\*\s*|dd\s*\*\s*|amzn\s+mktp\s+us\s*\*\s*(?=amazon)?"
    r")+",
    re.IGNORECASE,
)


def normalize_payee_match_pattern(raw_payee: str) -> str:
    """
    Normalizes a raw statement or user-entered payee into a lowercase merchant match pattern
    by collapsing whitespace, stripping common POS/ACH prefixes (`POS DEBIT`, `SQ *`, `TST*`),
    and stripping trailing store `#digits`, dates (`MM/DD`), and `4+`-digit reference codes
    while preserving merchant roots of at least 3 characters.
    """
    base = normalize_text_key(raw_payee)
    if not base:
        return ""
    stripped = _PAYEE_CARD_PREFIX_RE.sub("", base).strip(" -*:/#")
    cand = stripped if len(stripped) >= 3 else base

    for pat in (
        r"\s+\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?$",
        r"\s+(?:store|str|loc|unit)\s*#?\s*\d+$",
        r"\s+(?:ref|id|conf|auth|trace|chk|check)\s*[:#]?\s*[a-z0-9\-]{2,}$",
        r"\s*#\s*[a-z0-9\-]{1,12}$",
        r"\s+\*[a-z0-9]{4,12}$",
        r"\s+\d{4,}$",
    ):
        while True:
            nxt = re.sub(pat, "", cand, flags=re.IGNORECASE).strip(" -*:/#")
            if nxt != cand and len(nxt) >= 3:
                cand = nxt
            else:
                break

    cand = " ".join(cand.split())
    return cand if len(cand) >= 2 else base


def match_payee_rule(
    raw_payee: str,
    rules: Sequence[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Matches `raw_payee` against `payee_rules`, evaluating `exact` matches first, then
    longest-pattern `contains` matches (`source='manual'` prioritized on ties).
    """
    raw_clean = normalize_text_key(raw_payee)
    if not raw_clean or not rules:
        return None
    norm_pat = normalize_payee_match_pattern(raw_payee)

    exact_hits: List[Tuple[int, int, int, Dict[str, Any]]] = []
    contains_hits: List[Tuple[int, int, int, Dict[str, Any]]] = []

    for r in rules:
        pat = normalize_text_key(r.get("match_pattern"))
        if not pat:
            continue
        mode = str(r.get("match_mode") or "contains").strip().lower()
        is_manual_rank = 0 if str(r.get("source") or "learned").strip().lower() == "manual" else 1
        rid = int(r.get("id") or 0)
        if mode == "exact":
            if pat == raw_clean or (norm_pat and pat == norm_pat):
                exact_hits.append((is_manual_rank, -len(pat), rid, dict(r)))
        else:
            if pat in raw_clean or (norm_pat and pat in norm_pat):
                contains_hits.append((-len(pat), is_manual_rank, rid, dict(r)))

    if exact_hits:
        exact_hits.sort(key=lambda t: (t[0], t[1], t[2]))
        return exact_hits[0][3]
    if contains_hits:
        contains_hits.sort(key=lambda t: (t[0], t[1], t[2]))
        return contains_hits[0][3]
    return None


def validate_payee_rule_category(category: str) -> str:
    norm_cat = normalize_category_key(category)
    if norm_cat in _NON_ASSIGNABLE_PAYEE_RULE_CATEGORIES:
        raise ValueError(
            f"Category '{norm_cat}' cannot be assigned to a payee auto-categorization rule."
        )
    return norm_cat


def auto_learn_payee_rule_in_conn(
    conn: sqlite3.Connection,
    *,
    payee: str,
    category: str,
    now: str,
    allow_generic_tier_category: bool = False,
) -> None:
    """
    Quietly creates or updates a `source='learned'` rule for a plain cash entry without
    ever overwriting an existing `source='manual'` rule.
    """
    payee_clean = normalize_display_text(payee)
    if not payee_clean or len(payee_clean) > 160:
        return
    if normalize_text_key(payee_clean) in _GENERIC_NON_LEARNABLE_PAYEES:
        return
    cat_clean = str(category or "").strip().lower()
    if not cat_clean or cat_clean in _NON_ASSIGNABLE_PAYEE_RULE_CATEGORIES:
        return
    if not allow_generic_tier_category and cat_clean in ("essential", "other_inflow"):
        return
    try:
        norm_cat = normalize_category_key(cat_clean)
    except ValueError:
        return
    if norm_cat in _NON_ASSIGNABLE_PAYEE_RULE_CATEGORIES:
        return

    pat = normalize_payee_match_pattern(payee_clean)
    if len(pat) < 2 or pat in _GENERIC_NON_LEARNABLE_PAYEES:
        return

    existing = conn.execute(
        "SELECT id, source FROM payee_rules WHERE match_pattern = ?",
        (pat,),
    ).fetchone()
    if existing is not None:
        if str(existing["source"] or "").strip().lower() == "manual":
            return
        conn.execute(
            """
            UPDATE payee_rules
            SET normalized_payee = ?,
                category = ?,
                version = version + 1,
                updated_at = ?
            WHERE id = ?
            """,
            (payee_clean, norm_cat, now, int(existing["id"])),
        )
    else:
        conn.execute(
            """
            INSERT INTO payee_rules (
                match_pattern, normalized_payee, category, match_mode, source, version, updated_at
            ) VALUES (?, ?, ?, 'contains', 'learned', 1, ?)
            """,
            (pat, payee_clean, norm_cat, now),
        )


def _serialize_payee_rule_row(
    row: Mapping[str, Any],
    cat_display_by_key: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    ck = str(row["category"]).strip().lower()
    disp = (cat_display_by_key or {}).get(ck)
    return {
        "id": int(row["id"]),
        "match_pattern": str(row["match_pattern"]),
        "normalized_payee": str(row["normalized_payee"] or ""),
        "category": ck,
        "category_label": format_category_display_label(ck, disp),
        "match_mode": str(row["match_mode"] or "contains"),
        "source": str(row["source"] or "learned"),
        "version": int(row["version"] or 1),
        "updated_at": str(row["updated_at"] or ""),
    }


def list_payee_rules(db_path: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    """Lists all `payee_rules` ordered with `manual` rules first, then alphabetically by `match_pattern`."""
    init_database(db_path=db_path)
    with get_db_connection(db_path=db_path, write=False) as conn:
        cat_disp = {
            str(r["category_key"]).strip().lower(): str(r["display_name"] or "")
            for r in conn.execute("SELECT category_key, display_name FROM category_rules").fetchall()
        }
        rows = conn.execute(
            """
            SELECT * FROM payee_rules
            ORDER BY CASE WHEN source = 'manual' THEN 0 ELSE 1 END ASC,
                     match_pattern ASC,
                     id ASC
            """
        ).fetchall()
    return [_serialize_payee_rule_row(r, cat_disp) for r in rows]


def upsert_payee_rule(
    match_pattern: str,
    category: str,
    normalized_payee: str = "",
    match_mode: str = "contains",
    source: str = "manual",
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Creates or updates a `payee_rules` row by `match_pattern` under `DB_WRITE_LOCK`."""
    init_database(db_path=db_path)
    raw_pat = normalize_text_key(match_pattern)
    if not raw_pat:
        raise ValueError("match_pattern cannot be empty.")
    if len(raw_pat) > 160:
        raise ValueError("match_pattern must be 160 characters or fewer.")

    norm_payee = normalize_display_text(normalized_payee)
    if len(norm_payee) > 160:
        raise ValueError("normalized_payee must be 160 characters or fewer.")

    norm_cat = validate_payee_rule_category(category)
    norm_mode = str(match_mode or "contains").strip().lower()
    if norm_mode not in VALID_PAYEE_MATCH_MODES:
        raise ValueError(
            f"Invalid match_mode '{match_mode}'. Expected one of {sorted(VALID_PAYEE_MATCH_MODES)}."
        )
    norm_src = str(source or "manual").strip().lower()
    if norm_src not in VALID_PAYEE_RULE_SOURCES:
        raise ValueError(
            f"Invalid source '{source}'. Expected one of {sorted(VALID_PAYEE_RULE_SOURCES)}."
        )

    now = utc_now_iso()
    with get_db_connection(db_path=db_path, write=True) as conn:
        curr = conn.execute(
            "SELECT * FROM payee_rules WHERE match_pattern = ?",
            (raw_pat,),
        ).fetchone()
        if curr is not None:
            if expected_version is not None and int(curr["version"]) != int(expected_version):
                raise ConflictError(
                    f"Version conflict on payee_rule '{raw_pat}': expected {expected_version}, found {curr['version']}"
                )
            conn.execute(
                """
                UPDATE payee_rules
                SET normalized_payee = ?,
                    category = ?,
                    match_mode = ?,
                    source = ?,
                    version = version + 1,
                    updated_at = ?
                WHERE id = ?
                """,
                (norm_payee, norm_cat, norm_mode, norm_src, now, int(curr["id"])),
            )
            rule_id = int(curr["id"])
        else:
            if expected_version is not None and int(expected_version) != 0:
                raise ConflictError(
                    f"Version conflict on payee_rule '{raw_pat}': row does not exist yet (expected_version={expected_version})."
                )
            cur = conn.execute(
                """
                INSERT INTO payee_rules (
                    match_pattern, normalized_payee, category, match_mode, source, version, updated_at
                ) VALUES (?, ?, ?, ?, ?, 1, ?)
                """,
                (raw_pat, norm_payee, norm_cat, norm_mode, norm_src, now),
            )
            rule_id = int(cur.lastrowid)

        bump_state_revision("upsert_payee_rule", conn=conn)
        cat_disp = {
            str(r["category_key"]).strip().lower(): str(r["display_name"] or "")
            for r in conn.execute("SELECT category_key, display_name FROM category_rules").fetchall()
        }
        out = conn.execute("SELECT * FROM payee_rules WHERE id = ?", (rule_id,)).fetchone()
        return _serialize_payee_rule_row(out, cat_disp)


def update_payee_rule(
    rule_id: int,
    updates: Mapping[str, Any],
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Updates an existing `payee_rules` row with optimistic concurrency (`expected_version` -> `ConflictError`)."""
    init_database(db_path=db_path)
    rid = int(rule_id)
    now = utc_now_iso()
    with get_db_connection(db_path=db_path, write=True) as conn:
        curr = conn.execute("SELECT * FROM payee_rules WHERE id = ?", (rid,)).fetchone()
        if curr is None:
            raise LookupError(f"Payee rule id={rid} not found.")
        if expected_version is not None and int(curr["version"]) != int(expected_version):
            raise ConflictError(
                f"Version conflict on payee_rule {rid}: expected {expected_version}, found {curr['version']}"
            )

        next_pat = (
            normalize_text_key(updates["match_pattern"])
            if "match_pattern" in updates and updates["match_pattern"] is not None
            else str(curr["match_pattern"])
        )
        if not next_pat:
            raise ValueError("match_pattern cannot be empty.")
        if len(next_pat) > 160:
            raise ValueError("match_pattern must be 160 characters or fewer.")
        if next_pat != str(curr["match_pattern"]):
            dup = conn.execute(
                "SELECT id FROM payee_rules WHERE match_pattern = ? AND id != ?",
                (next_pat, rid),
            ).fetchone()
            if dup is not None:
                raise ValueError(f"A payee rule for pattern '{next_pat}' already exists.")

        next_norm_payee = (
            normalize_display_text(updates["normalized_payee"])
            if "normalized_payee" in updates and updates["normalized_payee"] is not None
            else str(curr["normalized_payee"] or "")
        )
        if len(next_norm_payee) > 160:
            raise ValueError("normalized_payee must be 160 characters or fewer.")

        next_cat = (
            validate_payee_rule_category(str(updates["category"]))
            if "category" in updates and updates["category"] is not None
            else str(curr["category"])
        )
        next_mode = (
            str(updates["match_mode"]).strip().lower()
            if "match_mode" in updates and updates["match_mode"] is not None
            else str(curr["match_mode"] or "contains")
        )
        if next_mode not in VALID_PAYEE_MATCH_MODES:
            raise ValueError(
                f"Invalid match_mode '{next_mode}'. Expected one of {sorted(VALID_PAYEE_MATCH_MODES)}."
            )
        next_src = (
            str(updates["source"]).strip().lower()
            if "source" in updates and updates["source"] is not None
            else "manual"
        )
        if next_src not in VALID_PAYEE_RULE_SOURCES:
            raise ValueError(
                f"Invalid source '{next_src}'. Expected one of {sorted(VALID_PAYEE_RULE_SOURCES)}."
            )

        conn.execute(
            """
            UPDATE payee_rules
            SET match_pattern = ?,
                normalized_payee = ?,
                category = ?,
                match_mode = ?,
                source = ?,
                version = version + 1,
                updated_at = ?
            WHERE id = ?
            """,
            (next_pat, next_norm_payee, next_cat, next_mode, next_src, now, rid),
        )
        bump_state_revision("update_payee_rule", conn=conn)
        cat_disp = {
            str(r["category_key"]).strip().lower(): str(r["display_name"] or "")
            for r in conn.execute("SELECT category_key, display_name FROM category_rules").fetchall()
        }
        out = conn.execute("SELECT * FROM payee_rules WHERE id = ?", (rid,)).fetchone()
        return _serialize_payee_rule_row(out, cat_disp)


def delete_payee_rule(
    rule_id: int,
    expected_version: Optional[int] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """Deletes a `payee_rules` row by `id` (with optional `expected_version` check) and bumps `state_revision`."""
    init_database(db_path=db_path)
    rid = int(rule_id)
    with get_db_connection(db_path=db_path, write=True) as conn:
        curr = conn.execute("SELECT version FROM payee_rules WHERE id = ?", (rid,)).fetchone()
        if curr is None:
            return False
        if expected_version is not None and int(curr["version"]) != int(expected_version):
            raise ConflictError(
                f"Version conflict on payee_rule {rid}: expected {expected_version}, found {curr['version']}"
            )
        conn.execute("DELETE FROM payee_rules WHERE id = ?", (rid,))
        bump_state_revision("delete_payee_rule", conn=conn)
        return True


def apply_payee_rules_to_existing_transactions(
    rule_id: Optional[int] = None,
    only_uncategorized: bool = False,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Applies active `payee_rules` (or a single `rule_id`) to plain non-split, non-transfer,
    non-superseded cash register entries in one atomic `DB_WRITE_LOCK` transaction.
    """
    init_database(db_path=db_path)
    eff_only_uncat = bool(only_uncategorized)
    now = utc_now_iso()
    with get_db_connection(db_path=db_path, write=True) as conn:
        if rule_id is not None:
            r_row = conn.execute("SELECT * FROM payee_rules WHERE id = ?", (int(rule_id),)).fetchone()
            if r_row is None:
                raise LookupError(f"Payee rule id={rule_id} not found.")
            rules = [dict(r_row)]
        else:
            rules = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT * FROM payee_rules
                    ORDER BY CASE WHEN source = 'manual' THEN 0 ELSE 1 END ASC,
                             LENGTH(match_pattern) DESC,
                             id ASC
                    """
                ).fetchall()
            ]

        if not rules:
            sys_row = conn.execute("SELECT state_revision FROM system_state WHERE id = 1").fetchone()
            return {
                "updated_count": 0,
                "updated_ids": [],
                "rules_evaluated": 0,
                "state_revision": int(sys_row["state_revision"]) if sys_row else 1,
            }

        cat_filter_sql = (
            "AND EB_LOWER(TRIM(COALESCE(category, ''))) IN ('', 'uncategorized', 'essential', 'other_inflow')"
            if eff_only_uncat
            else ""
        )
        cand_rows = conn.execute(
            f"""
            SELECT id, account_id, posted_date, tx_type, payee, amount, category, external_id, fingerprint
            FROM transactions
            WHERE COALESCE(is_split, 0) = 0
              AND COALESCE(reconcile_status, 'active') != 'superseded'
              AND tx_type IN (?, ?)
              AND transfer_account_id IS NULL
              AND transfer_tx_id IS NULL
              AND COALESCE(ticker, '') = ''
              AND ABS(COALESCE(shares_delta, 0.0)) = 0.0
              AND EB_LOWER(TRIM(COALESCE(category, ''))) NOT IN ('opening', 'adjustment', 'split', 'transfer', 'capex')
              {cat_filter_sql}
            ORDER BY id ASC
            """,
            (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT),
        ).fetchall()

        updated_ids: List[int] = []
        for row in cand_rows:
            matched = match_payee_rule(str(row["payee"] or ""), rules)
            if matched is None:
                continue
            target_cat = str(matched["category"]).strip().lower()
            norm_disp = str(matched.get("normalized_payee") or "").strip()
            target_payee = norm_disp if norm_disp else str(row["payee"] or "")
            cur_cat = str(row["category"] or "").strip().lower()
            cur_payee = str(row["payee"] or "")
            if target_cat == cur_cat and target_payee == cur_payee:
                continue

            tx_id = int(row["id"])
            cand_fp = compute_transaction_fingerprint(
                account_id=int(row["account_id"]),
                posted_date=str(row["posted_date"])[:10],
                amount=float(row["amount"]),
                payee=target_payee,
                external_id=row["external_id"],
                tx_type=str(row["tx_type"]),
                ticker="",
                shares_delta=0.0,
            )
            clash = conn.execute(
                "SELECT id FROM transactions WHERE fingerprint = ? AND id != ?",
                (cand_fp, tx_id),
            ).fetchone()
            final_fp = str(row["fingerprint"]) if clash is not None else cand_fp
            conn.execute(
                """
                UPDATE transactions
                SET payee = ?,
                    category = ?,
                    fingerprint = ?,
                    version = version + 1,
                    updated_at = ?
                WHERE id = ?
                """,
                (target_payee, target_cat, final_fp, now, tx_id),
            )
            updated_ids.append(tx_id)

        if updated_ids:
            bump_state_revision("apply_payee_rules", conn=conn)
        sys_after = conn.execute("SELECT state_revision FROM system_state WHERE id = 1").fetchone()
        return {
            "updated_count": len(updated_ids),
            "updated_ids": updated_ids,
            "rules_evaluated": len(rules),
            "state_revision": int(sys_after["state_revision"]) if sys_after else 1,
        }


def list_payee_autocomplete_suggestions(
    limit: int = 200,
    db_path: Optional[Union[str, Path]] = None,
    *,
    query: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Returns up to `limit` deduplicated `<datalist>` payee suggestions combining `payee_rules`
    with non-superseded plain cash register payees and their latest category, pushing optional
    `query` filtering into SQL (`EB_LOWER(...) LIKE ?`) before `LIMIT` (`P2-16`).
    """
    init_database(db_path=db_path)
    max_items = max(1, min(200, int(limit)))
    needle = normalize_text_key(query)
    like_pat: Optional[str] = None
    if needle:
        esc = needle.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like_pat = f"%{esc}%"

    with get_db_connection(db_path=db_path, write=False) as conn:
        cat_disp = {
            str(r["category_key"]).strip().lower(): str(r["display_name"] or "")
            for r in conn.execute("SELECT category_key, display_name FROM category_rules").fetchall()
        }
        if like_pat is not None:
            rule_rows = conn.execute(
                r"""
                SELECT match_pattern, normalized_payee, category, match_mode, source
                FROM payee_rules
                WHERE EB_LOWER(COALESCE(normalized_payee, '')) LIKE ? ESCAPE '\'
                   OR EB_LOWER(COALESCE(match_pattern, '')) LIKE ? ESCAPE '\'
                ORDER BY CASE WHEN source = 'manual' THEN 0 ELSE 1 END ASC,
                         updated_at DESC,
                         id DESC
                """,
                (like_pat, like_pat),
            ).fetchall()
            tx_rows = conn.execute(
                r"""
                SELECT payee,
                       EB_LOWER(TRIM(category)) AS cat,
                       posted_date,
                       id
                FROM transactions
                WHERE COALESCE(is_split, 0) = 0
                  AND COALESCE(reconcile_status, 'active') != 'superseded'
                  AND tx_type IN (?, ?)
                  AND transfer_account_id IS NULL
                  AND transfer_tx_id IS NULL
                  AND TRIM(COALESCE(payee, '')) != ''
                  AND EB_LOWER(TRIM(COALESCE(category, ''))) NOT IN ('opening', 'adjustment', 'split', 'transfer')
                  AND EB_LOWER(COALESCE(payee, '')) LIKE ? ESCAPE '\'
                ORDER BY posted_date DESC, id DESC
                """,
                (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT, like_pat),
            ).fetchall()
        else:
            rule_rows = conn.execute(
                """
                SELECT match_pattern, normalized_payee, category, match_mode, source
                FROM payee_rules
                ORDER BY CASE WHEN source = 'manual' THEN 0 ELSE 1 END ASC,
                         updated_at DESC,
                         id DESC
                """
            ).fetchall()
            tx_rows = conn.execute(
                """
                SELECT payee,
                       EB_LOWER(TRIM(category)) AS cat,
                       posted_date,
                       id
                FROM transactions
                WHERE COALESCE(is_split, 0) = 0
                  AND COALESCE(reconcile_status, 'active') != 'superseded'
                  AND tx_type IN (?, ?)
                  AND transfer_account_id IS NULL
                  AND transfer_tx_id IS NULL
                  AND TRIM(COALESCE(payee, '')) != ''
                  AND EB_LOWER(TRIM(COALESCE(category, ''))) NOT IN ('opening', 'adjustment', 'split', 'transfer')
                ORDER BY posted_date DESC, id DESC
                LIMIT 1500
                """,
                (TX_TYPE_CASH_IN, TX_TYPE_CASH_OUT),
            ).fetchall()

    tx_stats_by_lower: Dict[str, Dict[str, Any]] = {}
    for tr in tx_rows:
        p_disp = normalize_display_text(tr["payee"])
        p_low = normalize_text_key(p_disp)
        if not p_disp or p_low in _GENERIC_NON_LEARNABLE_PAYEES:
            continue
        cat_k = str(tr["cat"] or "").strip().lower()
        if p_low not in tx_stats_by_lower:
            tx_stats_by_lower[p_low] = {
                "payee": p_disp,
                "category": cat_k,
                "tx_count": 1,
            }
        else:
            tx_stats_by_lower[p_low]["tx_count"] += 1

    suggestions: List[Dict[str, Any]] = []
    seen_lower: Set[str] = set()

    for rr in rule_rows:
        norm_p = normalize_display_text(rr["normalized_payee"])
        pat_p = normalize_text_key(rr["match_pattern"])
        disp_payee = norm_p if norm_p else normalize_display_text(pat_p.title())
        low_key = normalize_text_key(disp_payee)
        if not disp_payee or low_key in seen_lower or low_key in _GENERIC_NON_LEARNABLE_PAYEES:
            continue
        seen_lower.add(low_key)
        ck = str(rr["category"] or "essential").strip().lower()
        stat = tx_stats_by_lower.get(low_key)
        suggestions.append(
            {
                "payee": disp_payee,
                "match_pattern": pat_p,
                "category": ck,
                "category_label": format_category_display_label(ck, cat_disp.get(ck)),
                "tx_count": int(stat["tx_count"]) if stat else 0,
                "from_rule": True,
            }
        )
        if len(suggestions) >= max_items:
            return suggestions

    for low_key, stat in tx_stats_by_lower.items():
        if low_key in seen_lower:
            continue
        seen_lower.add(low_key)
        ck = str(stat["category"] or "essential")
        suggestions.append(
            {
                "payee": str(stat["payee"]),
                "match_pattern": normalize_payee_match_pattern(str(stat["payee"])),
                "category": ck,
                "category_label": format_category_display_label(ck, cat_disp.get(ck)),
                "tx_count": int(stat["tx_count"]),
                "from_rule": False,
            }
        )
        if len(suggestions) >= max_items:
            break

    return suggestions


_REGISTER_BUCKET_MECHANICAL_CATS: Dict[str, Tuple[str, ...]] = {
    "trades": ("investment", "opening", "adjustment"),
    "transfers": (
        "transfer",
        "contribution",
        "nondeductible_ira_contribution",
        "employer_match",
        "taxable_withdrawal",
    ),
    "retirement": ("rmd", "qcd", "roth_conversion", "sepp_distribution"),
}
VALID_REGISTER_BUCKETS: frozenset[str] = frozenset(
    {
        "income",
        "earned",
        "ss_pension",
        "taxable_yield",
        "trades",
        "transfers",
        "retirement",
        "capex",
        "essential",
        "discretionary",
    }
)


def _load_flow_groups_by_cat_for_register(conn: sqlite3.Connection) -> Dict[str, str]:
    fg_map = {
        normalize_spending_or_system_category(str(r["category_key"]), ""): str(r["flow_group"]).strip().lower()
        for r in conn.execute("SELECT category_key, flow_group FROM category_rules").fetchall()
    }
    for cr in conn.execute(
        """
        SELECT DISTINCT EB_NORM_CAT(COALESCE(category, '')) AS ck FROM transactions
        UNION
        SELECT DISTINCT EB_NORM_CAT(COALESCE(category, '')) AS ck FROM transaction_splits
        """
    ).fetchall():
        ck = str(cr["ck"] or "").strip()
        if ck and ck not in fg_map:
            fg_map[ck] = infer_default_flow_group_for_category(ck)
    return fg_map


def _flat_or_split_bucket_sql(flat_pred: str, split_pred: str) -> str:
    return (
        f"((COALESCE(t.is_split, 0) = 0 AND ({flat_pred})) "
        f"OR (COALESCE(t.is_split, 0) = 1 AND EXISTS ("
        f"SELECT 1 FROM transaction_splits ts WHERE ts.transaction_id = t.id AND ({split_pred}))))"
    )


def build_register_bucket_where_clause(
    conn: sqlite3.Connection,
    bucket: str,
) -> Tuple[str, List[Any]]:
    """
    Builds an untruncated SQL `WHERE` predicate + parameter list matching `t` (`transactions`)
    and `a` (`accounts`) for any canonical `Accounts` register bucket filter, evaluating both
    non-split entries and `transaction_splits` lines across 100% of stored history via SQLite `category_rules`.
    """
    b_clean = str(bucket or "").strip().lower()
    if b_clean not in VALID_REGISTER_BUCKETS:
        raise ValueError(
            f"Invalid register bucket '{bucket}'. Expected one of {sorted(VALID_REGISTER_BUCKETS)}."
        )

    if b_clean == "trades":
        cats = _REGISTER_BUCKET_MECHANICAL_CATS["trades"]
        ph = ",".join("?" for _ in cats)
        return (
            _flat_or_split_bucket_sql(
                f"EB_LOWER(TRIM(COALESCE(t.tx_type, ''))) IN ('buy', 'sell', 'reinvest_div', 'shares_in', 'shares_out', 'stock_split') "
                f"OR EB_LOWER(TRIM(COALESCE(t.category, ''))) IN ({ph})",
                f"ts.transfer_account_id IS NULL AND EB_LOWER(TRIM(COALESCE(ts.category, ''))) IN ({ph})",
            ),
            [*cats, *cats],
        )

    if b_clean == "transfers":
        cats = _REGISTER_BUCKET_MECHANICAL_CATS["transfers"]
        ph = ",".join("?" for _ in cats)
        return (
            _flat_or_split_bucket_sql(
                f"EB_LOWER(TRIM(COALESCE(t.category, ''))) IN ({ph})",
                f"ts.transfer_account_id IS NOT NULL OR EB_LOWER(TRIM(COALESCE(ts.category, ''))) IN ({ph})",
            ),
            [*cats, *cats],
        )

    if b_clean == "retirement":
        cats = _REGISTER_BUCKET_MECHANICAL_CATS["retirement"]
        ph = ",".join("?" for _ in cats)
        return (
            _flat_or_split_bucket_sql(
                f"EB_LOWER(TRIM(COALESCE(t.category, ''))) IN ({ph})",
                f"EB_LOWER(TRIM(COALESCE(ts.category, ''))) IN ({ph})",
            ),
            [*cats, *cats],
        )

    if b_clean == "capex":
        capex_flat_or_split = _flat_or_split_bucket_sql(
            "EB_LOWER(TRIM(COALESCE(t.category, ''))) = 'capex'",
            "ts.transfer_account_id IS NULL AND EB_LOWER(TRIM(COALESCE(ts.category, ''))) = 'capex'",
        )
        return (
            f"(EXISTS (SELECT 1 FROM capex_items ci WHERE ci.linked_transaction_id = t.id AND COALESCE(ci.is_retired, 0) = 0) OR {capex_flat_or_split})",
            [],
        )

    fg_map = _load_flow_groups_by_cat_for_register(conn)

    if b_clean == "taxable_yield":
        yield_cats = sorted(ck for ck, fg in fg_map.items() if ck and fg == FLOW_GROUP_YIELD_INCOME)
        if not yield_cats:
            return ("0 = 1", [])
        ph = ",".join("?" for _ in yield_cats)
        inner = _flat_or_split_bucket_sql(
            f"COALESCE(t.amount, 0.0) > 0.0 AND EB_NORM_CAT(COALESCE(t.category, '')) IN ({ph})",
            f"ts.transfer_account_id IS NULL AND COALESCE(ts.amount, 0.0) > 0.0 AND EB_NORM_CAT(COALESCE(ts.category, '')) IN ({ph})",
        )
        return (
            f"(EB_LOWER(TRIM(COALESCE(a.account_type, ''))) NOT IN ('traditional', 'roth', 'hsa') AND {inner})",
            [*yield_cats, *yield_cats],
        )

    if b_clean in ("income", "earned", "ss_pension"):
        if b_clean == "income":
            target_fgs = INCOME_CATEGORY_FLOW_GROUPS
        elif b_clean == "earned":
            target_fgs = frozenset({FLOW_GROUP_EARNED_INCOME})
        else:
            target_fgs = frozenset({FLOW_GROUP_SOCIAL_SECURITY, FLOW_GROUP_PENSION_ANNUITY})
        cats_list = sorted(ck for ck, fg in fg_map.items() if ck and fg in target_fgs)
        if not cats_list:
            return ("0 = 1", [])
        ph = ",".join("?" for _ in cats_list)
        if b_clean == "income":
            non_int_cats = [c for c in cats_list if c != "interest"]
            has_interest = "interest" in cats_list
            if non_int_cats and has_interest:
                ph_non_int = ",".join("?" for _ in non_int_cats)
                flat_pred = f"EB_NORM_CAT(COALESCE(t.category, '')) IN ({ph_non_int}) OR (EB_LOWER(TRIM(COALESCE(t.category, ''))) = 'interest' AND COALESCE(t.amount, 0.0) > 0.0)"
                flat_params = list(non_int_cats)
            elif non_int_cats:
                ph_non_int = ",".join("?" for _ in non_int_cats)
                flat_pred = f"EB_NORM_CAT(COALESCE(t.category, '')) IN ({ph_non_int})"
                flat_params = list(non_int_cats)
            else:
                flat_pred = "EB_LOWER(TRIM(COALESCE(t.category, ''))) = 'interest' AND COALESCE(t.amount, 0.0) > 0.0"
                flat_params = []
            return (
                _flat_or_split_bucket_sql(
                    flat_pred,
                    f"ts.transfer_account_id IS NULL AND COALESCE(ts.amount, 0.0) > 0.0 AND EB_NORM_CAT(COALESCE(ts.category, '')) IN ({ph})",
                ),
                [*flat_params, *cats_list],
            )
        split_amt_guard = (
            "(COALESCE(ts.amount, 0.0) > 0.0 OR (ABS(COALESCE(ts.amount, 0.0)) > 1e-9 AND EB_LOWER(TRIM(COALESCE(a.account_type, ''))) NOT IN ('traditional', 'roth', 'hsa')))"
            if b_clean == "earned"
            else "COALESCE(ts.amount, 0.0) > 0.0"
        )
        return (
            _flat_or_split_bucket_sql(
                f"EB_NORM_CAT(COALESCE(t.category, '')) IN ({ph})",
                f"ts.transfer_account_id IS NULL AND {split_amt_guard} AND EB_NORM_CAT(COALESCE(ts.category, '')) IN ({ph})",
            ),
            [*cats_list, *cats_list],
        )

    matched_cats = sorted(ck for ck, fg in fg_map.items() if ck and fg == b_clean)
    neg_interest_bucket = (
        fg_map.get("interest")
        if fg_map.get("interest") in SPENDING_CATEGORY_FLOW_GROUPS
        else FLOW_GROUP_ESSENTIAL
    )
    include_neg_interest = neg_interest_bucket == b_clean
    if not matched_cats and not include_neg_interest:
        return ("0 = 1", [])
    if not matched_cats:
        return (
            _flat_or_split_bucket_sql(
                "EB_LOWER(TRIM(COALESCE(t.category, ''))) = 'interest' AND COALESCE(t.amount, 0.0) < 0.0",
                "ts.transfer_account_id IS NULL AND EB_LOWER(TRIM(COALESCE(ts.category, ''))) = 'interest' AND COALESCE(ts.amount, 0.0) < 0.0",
            ),
            [],
        )
    ph = ",".join("?" for _ in matched_cats)
    if include_neg_interest:
        return (
            _flat_or_split_bucket_sql(
                f"EB_NORM_CAT(COALESCE(t.category, '')) IN ({ph}) OR (EB_LOWER(TRIM(COALESCE(t.category, ''))) = 'interest' AND COALESCE(t.amount, 0.0) < 0.0)",
                f"ts.transfer_account_id IS NULL AND (EB_NORM_CAT(COALESCE(ts.category, '')) IN ({ph}) OR (EB_LOWER(TRIM(COALESCE(ts.category, ''))) = 'interest' AND COALESCE(ts.amount, 0.0) < 0.0))",
            ),
            [*matched_cats, *matched_cats],
        )
    return (
        _flat_or_split_bucket_sql(
            f"EB_NORM_CAT(COALESCE(t.category, '')) IN ({ph})",
            f"ts.transfer_account_id IS NULL AND EB_NORM_CAT(COALESCE(ts.category, '')) IN ({ph})",
        ),
        [*matched_cats, *matched_cats],
    )


_RETIREMENT_SPLIT_TRANSFER_CATS: frozenset[str] = frozenset(
    {
        *_REGISTER_BUCKET_MECHANICAL_CATS["retirement"],
        "contribution",
        "nondeductible_ira_contribution",
    }
)


def _build_register_category_predicate_sql(
    key: str,
    flat_cat_expr: str,
    split_cat_expr: str,
) -> str:
    if key == "transfer":
        split_clause = f"ts.transfer_account_id IS NOT NULL OR {split_cat_expr}"
    elif key in _RETIREMENT_SPLIT_TRANSFER_CATS:
        split_clause = split_cat_expr
    else:
        split_clause = f"ts.transfer_account_id IS NULL AND {split_cat_expr}"
    return _flat_or_split_bucket_sql(flat_cat_expr, split_clause)


def build_register_exact_category_where_clause(cat_clean: str) -> Tuple[str, List[Any]]:
    """
    Builds an untruncated SQL `WHERE` predicate + parameter list for exact `category` register
    filtering (including comma-delimited lists like `'rmd,qcd'`), matching
    `doesSplitLineMatchCategoryFilter` in `register_filter_sort.js` 1-to-1 across split lines
    carrying `transfer_account_id` and Unicode category names (`EB_LOWER`).
    """
    ck = str(cat_clean or "").strip().lower()
    if "," in ck:
        parts = [p.strip() for p in ck.split(",") if p.strip()]
        if len(parts) > 1:
            sub_clauses: List[str] = []
            sub_params: List[Any] = []
            for part in parts:
                sc, sp = build_register_exact_category_where_clause(part)
                sub_clauses.append(sc)
                sub_params.extend(sp)
            return "(" + " OR ".join(sub_clauses) + ")", sub_params
        ck = parts[0] if parts else ""
    sql = _build_register_category_predicate_sql(
        ck,
        "EB_LOWER(TRIM(COALESCE(t.category, ''))) = ?",
        "EB_LOWER(TRIM(COALESCE(ts.category, ''))) = ?",
    )
    return sql, [ck, ck]


def build_register_parent_category_where_clause(parent_clean: str) -> Tuple[str, List[Any]]:
    """
    Builds an untruncated SQL `WHERE` predicate + parameter list for hierarchical `parent:<key>`
    register filtering (`EB_LOWER(...) = pk OR SUBSTR(EB_LOWER(...), 1, len(pk)+1) = pk || ':'`),
    matching `doesSplitLineMatchCategoryFilter` and `filterTransactionsClientSide` in
    `register_filter_sort.js` 1-to-1 across split lines and paired transfers.
    """
    pk = normalize_text_key(parent_clean)
    if not pk:
        return "0 = 1", []
    prefix = f"{pk}:"
    prefix_len = len(pk) + 1
    sql = _build_register_category_predicate_sql(
        pk,
        "(EB_LOWER(TRIM(COALESCE(t.category, ''))) = ? OR SUBSTR(EB_LOWER(TRIM(COALESCE(t.category, ''))), 1, ?) = ?)",
        "(EB_LOWER(TRIM(COALESCE(ts.category, ''))) = ? OR SUBSTR(EB_LOWER(TRIM(COALESCE(ts.category, ''))), 1, ?) = ?)",
    )
    return sql, [pk, prefix_len, prefix, pk, prefix_len, prefix]


def build_register_search_where_clause(search: Optional[str]) -> Tuple[List[str], List[Any]]:
    """
    Builds whitespace-tokenized `EB_LOWER(...) LIKE ? ESCAPE '\\'` predicates so single-word,
    multi-word cross-column, and accented Unicode register queries match `register_filter_sort.js`.
    """
    q_clean = normalize_text_key(search)
    if not q_clean:
        return [], []
    clauses: List[str] = []
    params: List[Any] = []
    for tok in q_clean.split():
        t_esc = tok.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pat = f"%{t_esc}%"
        clauses.append(
            r"(EB_LOWER(COALESCE(t.payee, '')) LIKE ? ESCAPE '\' "
            r"OR EB_LOWER(COALESCE(t.memo, '')) LIKE ? ESCAPE '\' "
            r"OR EB_LOWER(COALESCE(t.ticker, '')) LIKE ? ESCAPE '\' "
            r"OR EB_LOWER(COALESCE(t.category, '')) LIKE ? ESCAPE '\' "
            r"OR EB_LOWER(COALESCE(a.name, '')) LIKE ? ESCAPE '\' "
            r"OR (COALESCE(t.is_split, 0) = 1 AND EXISTS ("
            r"SELECT 1 FROM transaction_splits ts WHERE ts.transaction_id = t.id "
            r"AND (EB_LOWER(COALESCE(ts.memo, '')) LIKE ? ESCAPE '\' "
            r"OR EB_LOWER(COALESCE(ts.category, '')) LIKE ? ESCAPE '\'))))"
        )
        params.extend([pat, pat, pat, pat, pat, pat, pat])
    return clauses, params


PAYEE_CATEGORY_KEYWORDS: Dict[str, str] = {
    "payroll": "salary", "paycheck": "salary", "wages": "salary", "direct deposit": "salary",
    "salary": "salary", "bonus": "bonus",
    "annuity": "annuity", "dividend": "dividend", "mortgage": "housing", "rent": "housing",
    "escrow": "housing", "whole foods": "groceries", "grocery": "groceries",
    "trader joe": "groceries", "costco": "groceries", "xcel": "utilities", "electric": "utilities",
    "water": "utilities", "insurance": "insurance", "geico": "insurance", "hospital": "healthcare",
    "pharmacy": "healthcare", "restaurant": "dining", "cafe": "dining", "airlines": "travel",
    "hotel": "travel", "transfer": "transfer", "rmd": "rmd", "qcd": "qcd",
    "qualified charitable distribution": "qcd", "roth conversion": "roth_conversion",
    "72t": "sepp_distribution", "sepp": "sepp_distribution", "roof": "capex", "hvac": "capex",
}


def infer_category(payee: str, amount: float, explicit_category: Optional[str] = None) -> str:
    """Infers canonical transaction category from explicit column or payee keywords."""
    if explicit_category and explicit_category.strip():
        norm_exp = normalize_spending_or_system_category(explicit_category)
        return LEGACY_IMPORT_CATEGORY_ALIASES.get(norm_exp, norm_exp)
    lower_p = payee.lower()
    for kw, cat in PAYEE_CATEGORY_KEYWORDS.items():
        if kw in lower_p:
            return cat
    return "other_inflow" if amount > 0 else "uncategorized"


def resolve_imported_payee_and_category(
    raw_payee: str,
    amount: float,
    explicit_category: Optional[str] = None,
    rules: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[str, str]:
    """
    Applies user/learned `payee_rules` before falling back to static `PAYEE_CATEGORY_KEYWORDS`.
    Returns `(resolved_payee, resolved_category)`.
    """
    clean_payee = str(raw_payee or "").strip()
    raw_exp_cat = str(explicit_category or "").strip()
    exp_cat = normalize_spending_or_system_category(raw_exp_cat, "") if raw_exp_cat else ""
    if exp_cat:
        exp_cat = LEGACY_IMPORT_CATEGORY_ALIASES.get(exp_cat, exp_cat)
    has_explicit = bool(exp_cat and exp_cat not in ("uncategorized", "unknown"))

    matched = match_payee_rule(clean_payee, rules) if (rules and clean_payee) else None
    if matched is not None:
        norm_disp = str(matched.get("normalized_payee") or "").strip()
        resolved_payee = norm_disp if norm_disp else clean_payee
        if has_explicit:
            return resolved_payee, exp_cat
        matched_cat = normalize_spending_or_system_category(str(matched.get("category") or ""), "")
        if matched_cat:
            return resolved_payee, LEGACY_IMPORT_CATEGORY_ALIASES.get(matched_cat, matched_cat)
    if has_explicit:
        return clean_payee, exp_cat
    return clean_payee, infer_category(clean_payee, amount, None)


def load_payee_rules_readonly(
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Loads `payee_rules` without creating a new SQLite file on pure preview calls."""
    target_db = Path(db_path) if db_path is not None else get_default_db_path()
    if not target_db.is_file() or target_db.stat().st_size == 0:
        return []
    try:
        return list_payee_rules(db_path=target_db)
    except Exception:
        return []


PRESERVED_RETIREMENT_UNLINK_CATEGORIES: frozenset[str] = frozenset(
    {
        "rmd",
        "qcd",
        "roth_conversion",
        "sepp_distribution",
        "taxable_withdrawal",
        "contribution",
        "nondeductible_ira_contribution",
    }
)


def normalize_unlinked_transfer_fields(
    tx_type: str,
    amount: float,
    category: Optional[str],
    transfer_account_id: Optional[int],
) -> Tuple[str, str]:
    """
    Canonical normalizer (`DRY-6` / `P1-07`) shared across `transactions.py`, `ingestion.py`,
    `quicken_import.py`, `moneydance_import.py`, and `backup_io.py`:
    whenever `tx_type == 'transfer'` has `transfer_account_id is None`, coerces `tx_type` to
    `'cash_in'` (`amount > 0`) or `'cash_out'` (`amount <= 0`) while preserving `'transfer'`
    (or an explicit retirement/transfer category) so subsequent register edits never fail.
    """
    norm_type = str(tx_type or "").strip().lower()
    raw_cat = str(category or "").strip()
    norm_cat = normalize_spending_or_system_category(raw_cat, "") if raw_cat else ""
    if norm_type == TX_TYPE_TRANSFER and transfer_account_id is None:
        coerced_type = infer_tx_type(
            tx_type=TX_TYPE_TRANSFER,
            amount=float(amount or 0.0),
            category=norm_cat or "transfer",
            transfer_account_id=None,
            demote_unlinked_transfer=True,
        )
        coerced_cat = norm_cat if norm_cat and norm_cat not in ("uncategorized", "unknown") else "transfer"
        return coerced_type, coerced_cat
    return norm_type, norm_cat


def demote_detached_transfer_row_in_conn(
    conn: sqlite3.Connection,
    row: Mapping[str, Any],
    now: str,
    *,
    preserve_transfer_category: bool = False,
    unwind_ported_retirement_category: bool = False,
    counterpart_was_liability: bool = False,
    row_is_liability: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Canonical detached-transfer demotion helper (`DRY-11`, `MF-26`) shared across
    `delete_account`, `cleanup_detached_counterpart_in_conn`, and `restore_transaction`.
    Demotes flat `tx_type='transfer'` rows to `'cash_in'`/`'cash_out'`, sets `category='adjustment'`
    on liability-to-liability refinance transfers, clears `transfer_account_id`/`transfer_tx_id`,
    and updates `fingerprint` + `version`.
    """
    m_id = int(row["id"])
    aid = int(row["account_id"])
    cp_amt = float(row["amount"] or 0.0)
    orig_tx_t = (
        str(row["tx_type"] or "").strip().lower()
        if ("tx_type" in row if isinstance(row, dict) else "tx_type" in row.keys())
        else TX_TYPE_TRANSFER
    )
    if orig_tx_t in SECURITY_TX_TYPES:
        cp_type = orig_tx_t
    else:
        cp_type = infer_cash_tx_type(cp_amt, zero_is_cash_out=preserve_transfer_category)

    eff_row_liab = row_is_liability
    if eff_row_liab is None and counterpart_was_liability:
        acct_r = conn.execute("SELECT account_type FROM accounts WHERE id = ?", (aid,)).fetchone()
        eff_row_liab = (
            str(acct_r["account_type"] or "").strip().lower() in LIABILITY_ACCOUNT_TYPES
            if acct_r is not None
            else False
        )

    raw_cat = str(row["category"] or "").strip()
    cp_cat_l = normalize_spending_or_system_category(raw_cat, "") if raw_cat else ""
    fallback_cat = "transfer" if preserve_transfer_category else ("other_inflow" if cp_amt >= 0.0 else "essential")
    if orig_tx_t not in SECURITY_TX_TYPES and bool(eff_row_liab) and bool(counterpart_was_liability):
        next_cat = "adjustment"
    elif cp_cat_l == "transfer" or (
        unwind_ported_retirement_category and cp_cat_l in PRESERVED_RETIREMENT_UNLINK_CATEGORIES
    ):
        next_cat = "transfer" if preserve_transfer_category else fallback_cat
    else:
        next_cat = cp_cat_l or fallback_cat

    cand_fp = compute_transaction_fingerprint(
        account_id=aid,
        posted_date=str(row["posted_date"])[:10],
        amount=cp_amt,
        payee=str(row["payee"] or ""),
        external_id=row["external_id"],
        tx_type=cp_type,
        ticker=str(row["ticker"] or ""),
        shares_delta=float(row["shares_delta"] or 0.0),
    )
    clash = conn.execute(
        "SELECT id FROM transactions WHERE fingerprint = ? AND id != ?",
        (cand_fp, m_id),
    ).fetchone()
    final_fp = str(row["fingerprint"]) if clash is not None else cand_fp
    conn.execute(
        """
        UPDATE transactions
        SET tx_type = ?,
            category = ?,
            transfer_account_id = NULL,
            transfer_tx_id = NULL,
            fingerprint = ?,
            version = version + 1,
            updated_at = ?
        WHERE id = ?
        """,
        (cp_type, next_cat, final_fp, now, m_id),
    )
    return {"id": m_id, "tx_type": cp_type, "category": next_cat, "fingerprint": final_fp}


def validate_security_account_types(
    accounts: Sequence[Mapping[str, Any]],
    transactions: Sequence[Mapping[str, Any]],
) -> None:
    """
    Rejects `account_overrides` or backup payloads that map an account containing active
    `SECURITY_TX_TYPES` or non-zero `shares_delta` rows onto a non-investment `account_type` (`P1-11`).
    """
    acct_info_by_id: Dict[Any, Tuple[str, str]] = {}
    for acct in accounts:
        if not isinstance(acct, Mapping):
            continue
        raw_id = acct.get("id")
        if raw_id is None:
            continue
        try:
            key: Any = int(raw_id) if not isinstance(raw_id, bool) else raw_id
        except (TypeError, ValueError):
            key = str(raw_id).strip()
        a_type = str(acct.get("account_type") or "").strip().lower()
        a_name = str(acct.get("name") or f"Account {key}").strip()
        acct_info_by_id[key] = (a_name, a_type)

    for tx in transactions:
        if not isinstance(tx, Mapping):
            continue
        rec_st = str(tx.get("reconcile_status") or RECONCILE_STATUS_ACTIVE).strip().lower()
        if rec_st == RECONCILE_STATUS_SUPERSEDED:
            continue
        raw_aid = tx.get("account_id")
        if raw_aid is None:
            continue
        try:
            aid_key: Any = int(raw_aid) if not isinstance(raw_aid, bool) else raw_aid
        except (TypeError, ValueError):
            aid_key = str(raw_aid).strip()
        info = acct_info_by_id.get(aid_key)
        if info is None:
            continue
        acct_name, acct_type = info
        if acct_type in INVESTMENT_ACCOUNT_TYPES:
            continue
        tx_t = str(tx.get("tx_type") or "").strip().lower()
        try:
            sh_d = abs(float(tx.get("shares_delta") or 0.0))
        except (TypeError, ValueError, OverflowError):
            sh_d = 0.0
        if tx_t in SECURITY_TX_TYPES or sh_d > 1e-9:
            raise ValueError(
                f"Account '{acct_name}' cannot use non-investment account_type '{acct_type}' "
                f"because it contains security share transactions ({tx_t or 'shares'}). "
                f"Choose one of {sorted(INVESTMENT_ACCOUNT_TYPES)}."
            )

