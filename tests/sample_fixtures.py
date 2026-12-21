"""
Test helper: loads sample backup files into a sandbox database through the same
`import_backup_dict()` path that user imports use, re-exporting production `shift_sample_dates`
(`ebenezer.datafile_manager`) and providing a single shared independent raw-JSON cash-flow
oracle (`DRY-33`, `MF-24`) shared by `test_sample_files.py` and `test_e2e_scenario_gui_oracle.py`.
"""

from datetime import date, timedelta
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from ebenezer.config import (
    CANONICAL_SEED_CATEGORY_MAP,
    FLOW_GROUP_EARNED_INCOME,
    FLOW_GROUP_NON_RECURRING,
    FLOW_GROUP_OTHER_INFLOW,
    FLOW_GROUP_PENSION_ANNUITY,
    FLOW_GROUP_RETIREMENT_CONTRIBUTION,
    FLOW_GROUP_SOCIAL_SECURITY,
    FLOW_GROUP_YIELD_INCOME,
    LEGACY_SPEND_TIER_TO_FLOW_GROUP,
    LIABILITY_ACCOUNT_TYPES,
    SPENDING_CATEGORY_FLOW_GROUPS,
    TAX_SHELTERED_ACCOUNT_TYPES,
)
from ebenezer.database import import_backup_dict
from ebenezer.datafile_manager import shift_sample_dates
from ebenezer.finance.date_utils import add_years_clamped

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "ebenezer" / "data" / "samples"
DEMO_DATA_FILE = SAMPLES_DIR / "demo_data.json"
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "samples"

EXT_RET_CONTRIB_CATS: Set[str] = {
    k
    for k, (_, fg, _, _) in CANONICAL_SEED_CATEGORY_MAP.items()
    if fg == FLOW_GROUP_RETIREMENT_CONTRIBUTION
}


def fixture_path(name: str) -> Path:
    """Resolves `demo` / `demo_data` and bundled sample names in `ebenezer/data/samples/`, else `tests/fixtures/samples/`."""
    if name in ("demo", "demo_data"):
        return DEMO_DATA_FILE
    bundled = SAMPLES_DIR / f"{name}.json"
    if bundled.is_file():
        return bundled
    path = FIXTURE_DIR / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Unknown sample fixture '{name}' (expected {bundled} or {path}).")
    return path


def load_sample_file(
    name: str,
    db_path: Union[str, Path],
    shift_to_today: bool = True,
) -> Dict[str, int]:
    """Loads fixture `name` into `db_path` and returns per-table row counts."""
    state = json.loads(fixture_path(name).read_text(encoding="utf-8"))
    if shift_to_today:
        state = shift_sample_dates(state)
    return import_backup_dict(state, db_path=db_path)


def compute_raw_json_register_cash_flow_oracle(
    tables: Dict[str, Any],
    *,
    today: date,
    cutoff_iso: Optional[str] = None,
    open_loan_ids: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """
    Independent raw-JSON trailing-12-month cash-flow oracle (`DRY-33`) using exact 1-year
    half-open bounds `(add_years_clamped(today, -1) + timedelta(days=1))..today` (`MF-24`)
    without calling any `ebenezer/db/*` repository helpers.
    """
    today_iso = today.isoformat()
    resolved_cutoff = cutoff_iso or (add_years_clamped(today, -1) + timedelta(days=1)).isoformat()

    accounts = tables.get("accounts", [])
    acct_by_id = {int(a["id"]): a for a in accounts}
    txs = tables.get("transactions", [])
    splits = tables.get("transaction_splits", [])
    capex_items = tables.get("capex_items", [])
    cat_rules = tables.get("category_rules", [])

    active_today_txs = [
        t
        for t in txs
        if str(t.get("reconcile_status") or "active") != "superseded"
        and str(t["posted_date"])[:10] <= today_iso
    ]

    cf_dates: List[str] = []
    for t in active_today_txs:
        cat_l = str(t.get("category") or "").strip().lower()
        if cat_l == "opening":
            continue
        tx_t = str(t.get("tx_type") or "cash_out").strip().lower()
        acct = acct_by_id[int(t["account_id"])]
        at_l = str(acct["account_type"]).strip().lower()
        amt_f = float(t["amount"])
        if tx_t in ("cash_in", "cash_out"):
            if (
                at_l in ("traditional", "roth", "hsa")
                and amt_f > 0.0
                and int(t.get("is_split") or 0) == 0
                and cat_l not in EXT_RET_CONTRIB_CATS | {"rmd", "roth_conversion", "sepp_distribution"}
            ):
                continue
            cf_dates.append(str(t["posted_date"])[:10])
        elif tx_t == "shares_in" and cat_l in EXT_RET_CONTRIB_CATS:
            cf_dates.append(str(t["posted_date"])[:10])
        elif (
            at_l == "loan"
            and amt_f > 0.0
            and (
                tx_t == "transfer"
                or t.get("transfer_account_id") is not None
                or t.get("transfer_tx_id") is not None
            )
        ):
            cf_dates.append(str(t["posted_date"])[:10])

    span_days = max(1, (today - date.fromisoformat(min(cf_dates))).days + 1) if cf_dates else 0
    reg_months = (
        round(max(12.0, span_days / 30.4375) if span_days >= 350 else (span_days / 30.4375), 1)
        if span_days > 0
        else 0.0
    )

    splits_by_tx: Dict[int, List[Dict[str, Any]]] = {}
    for sp in splits:
        splits_by_tx.setdefault(int(sp["transaction_id"]), []).append(sp)
    linked_capex_ids = {
        int(c["linked_transaction_id"])
        for c in capex_items
        if c.get("linked_transaction_id") is not None and not bool(c.get("is_retired"))
    }
    fg_by_cat: Dict[str, str] = {
        k: fg for k, (_, fg, _, _) in CANONICAL_SEED_CATEGORY_MAP.items()
    }
    for r in cat_rules:
        ck_r = str(r["category_key"]).strip().lower()
        raw_fg = str(r.get("flow_group") or "").strip().lower()
        if not raw_fg:
            raw_fg = LEGACY_SPEND_TIER_TO_FLOW_GROUP.get(
                str(r.get("spend_tier") or "").strip().lower(), "essential"
            )
        fg_by_cat[ck_r] = raw_fg
    ignored_cats = {ck for ck, fg in fg_by_cat.items() if fg == FLOW_GROUP_NON_RECURRING}

    eff_loan_ids = (
        open_loan_ids
        if open_loan_ids is not None
        else {
            int(a["id"])
            for a in accounts
            if not bool(a.get("is_closed"))
            and str(a.get("account_type") or "").strip().lower() == "loan"
        }
    )

    raw_earned = 0.0
    raw_ss_pen = 0.0
    raw_yield = 0.0
    raw_trad_p1 = 0.0
    raw_trad_p2 = 0.0
    raw_roth_p1 = 0.0
    raw_roth_p2 = 0.0
    raw_loan_xfers_by_aid: Dict[int, float] = {}
    cat_out: Dict[str, float] = {}
    cat_cr: Dict[str, float] = {}

    def _accum_leg(amt_v: float, cat_v: str, at_v: str) -> None:
        nonlocal raw_earned, raw_ss_pen, raw_yield
        fg_v = fg_by_cat.get(cat_v, "essential")
        if amt_v > 0.0:
            if at_v in TAX_SHELTERED_ACCOUNT_TYPES:
                return
            if fg_v == FLOW_GROUP_EARNED_INCOME:
                raw_earned += amt_v
            elif fg_v in (FLOW_GROUP_SOCIAL_SECURITY, FLOW_GROUP_PENSION_ANNUITY):
                raw_ss_pen += amt_v
            elif fg_v == FLOW_GROUP_YIELD_INCOME:
                raw_yield += amt_v
            elif fg_v == FLOW_GROUP_OTHER_INFLOW:
                pass
            elif fg_v in SPENDING_CATEGORY_FLOW_GROUPS:
                cat_cr[cat_v] = cat_cr.get(cat_v, 0.0) + amt_v
        elif amt_v < 0.0 and fg_v in SPENDING_CATEGORY_FLOW_GROUPS:
            cat_out[cat_v] = cat_out.get(cat_v, 0.0) + abs(amt_v)

    for t in active_today_txs:
        p_iso = str(t["posted_date"])[:10]
        if p_iso < resolved_cutoff:
            continue
        tx_id = int(t["id"])
        acct = acct_by_id[int(t["account_id"])]
        at_v = str(acct["account_type"]).strip().lower()
        ow_v = str(acct.get("owner") or "person_1").strip().lower()
        is_inh = bool(acct.get("is_inherited"))
        tx_t = str(t.get("tx_type") or "cash_out").strip().lower()
        amt_v = float(t["amount"])
        cat_v = str(t.get("category") or "").strip().lower()

        src_xfer_aid = t.get("transfer_account_id")
        src_xfer_type = (
            str(acct_by_id[int(src_xfer_aid)]["account_type"]).strip().lower()
            if src_xfer_aid is not None and int(src_xfer_aid) in acct_by_id
            else ""
        )
        if (
            int(t["account_id"]) in eff_loan_ids
            and amt_v > 0.0
            and cat_v != "opening"
            and src_xfer_type not in LIABILITY_ACCOUNT_TYPES
            and (
                tx_t == "transfer"
                or t.get("transfer_account_id") is not None
                or t.get("transfer_tx_id") is not None
            )
        ):
            raw_loan_xfers_by_aid[int(t["account_id"])] = (
                raw_loan_xfers_by_aid.get(int(t["account_id"]), 0.0) + amt_v
            )

        is_ext_ret_row = (
            not is_inh
            and at_v in ("traditional", "roth", "hsa")
            and t.get("transfer_account_id") is None
            and t.get("transfer_tx_id") is None
            and tx_t != "transfer"
        )

        if int(t.get("is_split") or 0) == 1:
            if tx_id in linked_capex_ids:
                continue
            for sp in splits_by_tx.get(tx_id, []):
                sp_amt = float(sp["amount"])
                sp_cat = str(sp.get("category") or "").strip().lower()
                if (
                    sp.get("transfer_account_id") is not None
                    or sp.get("transfer_tx_id") is not None
                    or sp_cat == "transfer"
                ):
                    continue
                if sp_amt < 0.0 and sp_cat == "interest" and at_v in ("credit_card", "loan"):
                    sp_cat = "interest_expense"
                if is_ext_ret_row and tx_t == "cash_in" and sp_amt > 0.0 and sp_cat in EXT_RET_CONTRIB_CATS:
                    if at_v == "traditional":
                        if ow_v == "person_2":
                            raw_trad_p2 += sp_amt
                        else:
                            raw_trad_p1 += sp_amt
                    else:
                        if ow_v == "person_2":
                            raw_roth_p2 += sp_amt
                        else:
                            raw_roth_p1 += sp_amt
                if sp_cat == "capex":
                    continue
                if tx_t in ("cash_in", "cash_out"):
                    _accum_leg(sp_amt, sp_cat, at_v)
            continue

        if is_ext_ret_row and cat_v in EXT_RET_CONTRIB_CATS:
            c_val = 0.0
            if tx_t == "cash_in" and amt_v > 0.0:
                c_val = amt_v
            elif tx_t == "shares_in" and float(t.get("shares_delta") or 0.0) > 0.0:
                cb_d = float(t.get("cost_basis_delta") or 0.0)
                c_val = (
                    cb_d
                    if cb_d > 0.0
                    else float(t["shares_delta"]) * float(t.get("price_per_share") or 0.0)
                )
            if c_val > 0.0:
                if at_v == "traditional":
                    if ow_v == "person_2":
                        raw_trad_p2 += c_val
                    else:
                        raw_trad_p1 += c_val
                else:
                    if ow_v == "person_2":
                        raw_roth_p2 += c_val
                    else:
                        raw_roth_p1 += c_val

        if tx_id in linked_capex_ids or cat_v == "capex":
            continue
        if tx_t not in ("cash_in", "cash_out"):
            continue
        if amt_v < 0.0 and cat_v == "interest" and at_v in ("credit_card", "loan"):
            cat_v = "interest_expense"
        _accum_leg(amt_v, cat_v, at_v)

    core_spend_unscaled = sum(
        round(max(0.0, cat_out.get(ck, 0.0) - cat_cr.get(ck, 0.0)), 2)
        for ck in (set(cat_out) | set(cat_cr))
        if ck not in ignored_cats
    )

    return {
        "cutoff_iso": resolved_cutoff,
        "cf_dates": cf_dates,
        "span_days": span_days,
        "register_months": reg_months,
        "earned_unscaled": raw_earned,
        "ss_pen_unscaled": raw_ss_pen,
        "yield_unscaled": raw_yield,
        "trad_p1_unscaled": raw_trad_p1,
        "trad_p2_unscaled": raw_trad_p2,
        "roth_p1_unscaled": raw_roth_p1,
        "roth_p2_unscaled": raw_roth_p2,
        "ext_contrib_unscaled": raw_trad_p1 + raw_trad_p2 + raw_roth_p1 + raw_roth_p2,
        "core_spend_unscaled": core_spend_unscaled,
        "loan_xfers_by_aid_unscaled": raw_loan_xfers_by_aid,
    }
