"""
Today-Scoped Portfolio Bucket Aggregation & Mark-to-Market Net Worth History.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import logging
import math
from pathlib import Path
import sqlite3
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from ebenezer.config import (
    ACCOUNT_OWNER_PERSON_2,
    ACCOUNT_TYPE_HSA,
    ACCOUNT_TYPE_OTHER_ASSET,
    ACCOUNT_TYPE_ROTH,
    ACCOUNT_TYPE_TAXABLE,
    ACCOUNT_TYPE_TRADITIONAL,
    ASSET_CLASS_BOND,
    ASSET_CLASS_CASH,
    ASSET_CLASS_STOCK,
    CASH_ACCOUNT_TYPES,
    DecumulationKeys,
    ENTRY_SOURCE_DOWNLOADED,
    INHERITABLE_ACCOUNT_TYPES,
    INVESTMENT_ACCOUNT_TYPES,
    LIABILITY_ACCOUNT_TYPES,
    LIMIT_QCD_PER_PERSON_2026,
    PRIMARY_PORTFOLIO_ID,
    SECURITY_TX_TYPES,
    TX_TYPE_BALANCE_ADJUSTMENT,
    TX_TYPE_OPENING_CASH,
    TX_TYPE_SHARES_IN,
    TX_TYPE_SHARES_OUT,
    TX_TYPE_STOCK_SPLIT,
    TX_TYPE_TRANSFER,
    QCD_ELIGIBLE_AGE,
)
from ebenezer.finance.date_utils import add_years_clamped, user_today
from ebenezer.finance.tax_engine import (
    FILING_STATUS_MARRIED_JOINT,
    get_rmd_start_age,
    normalize_filing_status,
    resolve_effective_has_partner,
    resolve_effective_individual_owner,
)
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    extract_register_trade_unit_price,
    hydrate_account_row,
)
from ebenezer.db.connection import get_active_user_timezone, get_db_connection
from ebenezer.db.profile_and_quotes import get_user_profile
from ebenezer.db.transactions import load_splits_by_tx_ids
from ebenezer.market_data import (
    is_synthetic_or_non_yahoo_symbol,
    query_eod_coverage_by_ticker,
    seed_offline_market_data_if_available,
)
from ebenezer.ticker_metadata import (
    SPLIT_VALUATION_SQL_COLS,
    SplitValuationContext,
    build_post_date_split_adjustments,
    build_split_valuation_context,
    lookup_post_date_split_factor,
    scale_quote_for_register_splits,
)

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class RetirementDistributionSummary:
    """Classified YTD retirement distribution outflows from a single `transactions` row."""

    rmd: float = 0.0
    raw_qcd: float = 0.0
    eligible_qcd: float = 0.0
    ineligible_employer_qcd: float = 0.0
    under_age_qcd: float = 0.0
    roth_conversion: float = 0.0
    sepp_distribution: float = 0.0

    @property
    def total_prior_bal_addback(self) -> float:
        return self.rmd + self.raw_qcd + self.roth_conversion + self.sepp_distribution


def evaluate_retirement_distribution_row(
    row: Mapping[str, Any],
    splits: Sequence[Mapping[str, Any]],
    *,
    account_type: str,
    is_inherited: bool,
    is_employer_plan: bool,
    owner_age: int,
    share_unit_price_fn: Optional[Callable[[Mapping[str, Any]], float]] = None,
) -> RetirementDistributionSummary:
    """
    Canonical classifier/aggregator for `rmd`, `qcd`, `roth_conversion`, and `sepp_distribution`
    outflows, shared across `compute_portfolio_buckets` (Day-0 RMD base reconstruction, Beneficiary
    IRA YTD tracking, and household YTD buckets) and `compute_register_cash_flow_telemetry`.

    Enforces:
      1. Strictly negative outflows (`sp_amt < 0` on split legs; `r_amt < 0` or `r_amt == 0 and r_sh < 0`
         on flat rows) from `ACCOUNT_TYPE_TRADITIONAL` source accounts (`P0-08`).
      2. Personal-IRA-only eligibility (`not is_inherited`) on `roth_conversion` and `sepp_distribution`;
         non-employer IRA + `owner_age >= QCD_ELIGIBLE_AGE` on `eligible_qcd`.
      3. Credits negative `taxes` withholding split legs on a Traditional/Inherited IRA split parent
         whose distribution leg is `rmd` or `sepp_distribution` (never `qcd`) toward gross RMD/SEPP (`P1-15`).
    """
    norm_acct_type = str(account_type or "").strip().lower()
    if norm_acct_type != ACCOUNT_TYPE_TRADITIONAL:
        return RetirementDistributionSummary()

    emp_personal = bool(is_employer_plan) and not bool(is_inherited)
    rmd_val = 0.0
    raw_qcd_val = 0.0
    roth_conv_val = 0.0
    sepp_val = 0.0

    if int(row["is_split"] or 0) == 1:
        taxes_withheld = 0.0
        has_rmd_leg = False
        has_sepp_leg = False
        for sp in splits:
            sp_amt = float(sp["amount"] or 0.0)
            if sp_amt >= 0.0:
                continue
            sp_cat = str(sp["category"] or "").strip().lower()
            dist_v = abs(sp_amt)
            if sp_cat == "rmd":
                rmd_val += dist_v
                has_rmd_leg = True
            elif sp_cat == "qcd":
                raw_qcd_val += dist_v
            elif sp_cat == "roth_conversion" and not is_inherited:
                roth_conv_val += dist_v
            elif sp_cat == "sepp_distribution" and not is_inherited:
                sepp_val += dist_v
                has_sepp_leg = True
            elif sp_cat == "taxes" and sp.get("transfer_account_id") is None:
                taxes_withheld += dist_v
        if taxes_withheld > 0.0:
            if has_rmd_leg:
                rmd_val += taxes_withheld
            elif has_sepp_leg:
                sepp_val += taxes_withheld
    else:
        r_cat = str(row["category"] or "").strip().lower()
        if r_cat not in ("rmd", "qcd", "roth_conversion", "sepp_distribution"):
            return RetirementDistributionSummary()
        r_amt = float(row["amount"] or 0.0)
        r_sh = float(row["shares_delta"] or 0.0)
        if r_amt < 0.0:
            dist_v = abs(r_amt)
        elif r_amt == 0.0 and r_sh < 0.0:
            unit_px = (
                float(share_unit_price_fn(row))
                if share_unit_price_fn is not None
                else float(row["price_per_share"] or 0.0)
            )
            dist_v = abs(r_sh * unit_px)
        else:
            dist_v = 0.0
        if dist_v <= 0.0:
            return RetirementDistributionSummary()
        if r_cat == "rmd":
            rmd_val = dist_v
        elif r_cat == "qcd":
            raw_qcd_val = dist_v
        elif r_cat == "roth_conversion" and not is_inherited:
            roth_conv_val = dist_v
        elif r_cat == "sepp_distribution" and not is_inherited:
            sepp_val = dist_v

    elig_qcd = 0.0
    inelig_emp_qcd = 0.0
    under_age_qcd = 0.0
    if raw_qcd_val > 0.0:
        if emp_personal:
            inelig_emp_qcd = raw_qcd_val
        elif int(owner_age) < QCD_ELIGIBLE_AGE:
            under_age_qcd = raw_qcd_val
        else:
            elig_qcd = raw_qcd_val

    return RetirementDistributionSummary(
        rmd=rmd_val,
        raw_qcd=raw_qcd_val,
        eligible_qcd=elig_qcd,
        ineligible_employer_qcd=inelig_emp_qcd,
        under_age_qcd=under_age_qcd,
        roth_conversion=roth_conv_val,
        sepp_distribution=sepp_val,
    )


def build_ytd_share_unit_price_resolver(
    conn: sqlite3.Connection,
    rows: Sequence[Mapping[str, Any]],
    as_of_iso: str,
    *,
    split_ctx: Optional[SplitValuationContext] = None,
) -> Callable[[Mapping[str, Any]], float]:
    """
    Canonical share unit-price resolver for in-kind `shares_in` / `shares_out` register rows
    (`price_per_share == 0.0` fallback via `market_prices` EOD/spot + split-adjustment scaling),
    shared across `compute_portfolio_buckets` and `compute_register_cash_flow_telemetry`.
    """
    needed_syms: Set[str] = set()
    for r in rows:
        sym = str(r["ticker"] or "").strip().upper()
        if not sym or sym == "CASH":
            continue
        tx_t = str(r["tx_type"] or "").strip().lower()
        sh_d = float(r["shares_delta"] or 0.0)
        if (tx_t == TX_TYPE_SHARES_IN and sh_d > 1e-9) or (
            tx_t == TX_TYPE_SHARES_OUT and sh_d < -1e-9
        ):
            needed_syms.add(sym)

    if not needed_syms:
        return lambda row: float(extract_register_trade_unit_price(row) or 0.0)  # type: ignore[arg-type]

    sym_list = sorted(needed_syms)
    if split_ctx is None:
        ph_syms = ",".join("?" for _ in sym_list)
        acct_sym_rows = conn.execute(
            f"""
            SELECT {SPLIT_VALUATION_SQL_COLS}, category, reconcile_status
            FROM transactions
            WHERE UPPER(TRIM(COALESCE(ticker, ''))) IN ({ph_syms})
              AND COALESCE(reconcile_status, 'active') != 'superseded'
            ORDER BY SUBSTR(posted_date, 1, 10) ASC, id ASC
            """,
            sym_list,
        ).fetchall()
        split_ctx = build_split_valuation_context(conn, acct_sym_rows, sym_list)

    ph_ytd = ",".join("?" for _ in sym_list)
    ytd_mp_rows = conn.execute(
        f"""
        SELECT ticker, price_date, close_price
        FROM market_prices
        WHERE ticker IN ({ph_ytd}) AND price_date <= ? AND close_price > 0.0
        ORDER BY ticker ASC, price_date ASC
        """,
        [*sym_list, as_of_iso],
    ).fetchall()
    mp_bars: Dict[str, List[Tuple[str, float]]] = {}
    for ym in ytd_mp_rows:
        mp_bars.setdefault(str(ym["ticker"]).upper(), []).append(
            (str(ym["price_date"])[:10], float(ym["close_price"]))
        )

    def _resolve(row: Mapping[str, Any]) -> float:
        direct_px = extract_register_trade_unit_price(row)  # type: ignore[arg-type]
        if direct_px is not None and direct_px > 0.0:
            return float(direct_px)
        sym_u = str(row["ticker"] or "").strip().upper()
        dt_u = str(row["posted_date"])[:10]
        aid_u = int(row["account_id"])
        bars_u = mp_bars.get(sym_u) or []
        if bars_u:
            chosen_dt, chosen_px = bars_u[0]
            for b_dt, b_px in bars_u:
                if b_dt <= dt_u:
                    chosen_dt, chosen_px = b_dt, b_px
                else:
                    break
            return scale_quote_for_register_splits(
                split_ctx, aid_u, sym_u, chosen_px, chosen_dt, dt_u, from_market_prices=True
            )
        return 0.0

    return _resolve


def compute_ytd_retirement_distributions_in_conn(
    conn: sqlite3.Connection,
    *,
    ytd_start_iso: str,
    as_of_iso: str,
    has_partner: bool,
    p1_age: int,
    p2_age: int,
    p1_birth_year: Optional[int] = None,
    p2_birth_year: Optional[int] = None,
    split_ctx: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Canonical YTD retirement distribution aggregator (`DRY-15`, `MF-01`, `MF-02`, `MF-07`)
    shared across `compute_portfolio_buckets` and `compute_register_cash_flow_telemetry`:
      - Enforces the statutory `$111,000` (`LIMIT_QCD_PER_PERSON_2026`) per-owner annual QCD cap
        across personal + beneficiary Traditional IRAs in chronological `(posted_date ASC, id ASC)` order.
      - Reclassifies over-cap (`> $111,000`), workplace `401(k)` (`is_employer_plan`), and under-`70.5`
        Traditional `qcd` withdrawals into `rmd_withdrawn_ytd` + `person_*_emp_rmd_withdrawn_ytd`
        (when RMD-eligible) or `person_*_non_rmd_trad_withdrawn_ytd` (entering Year-0 ordinary income
        and `< 59.5` Rule 72(t) penalty bases when under RMD start age).
    """
    ytd_dist_rows = conn.execute(
        """
        SELECT t.id, t.account_id, t.posted_date, t.is_split, t.tx_type, t.amount,
               t.ticker, t.shares_delta, t.price_per_share, t.cost_basis_delta, t.fee,
               t.category, t.transfer_tx_id, a.account_type, a.owner,
               a.is_inherited, a.is_employer_plan
        FROM transactions t
        JOIN accounts a ON a.id = t.account_id
        WHERE SUBSTR(t.posted_date, 1, 10) >= ?
          AND SUBSTR(t.posted_date, 1, 10) <= ?
          AND COALESCE(t.reconcile_status, 'active') != 'superseded'
          AND (
              t.is_split = 1
              OR EB_LOWER(TRIM(COALESCE(t.category, ''))) IN ('rmd', 'qcd', 'roth_conversion', 'sepp_distribution')
          )
        ORDER BY SUBSTR(t.posted_date, 1, 10) ASC, t.id ASC
        """,
        (ytd_start_iso, as_of_iso),
    ).fetchall()
    ytd_split_ids = [int(r["id"]) for r in ytd_dist_rows if int(r["is_split"] or 0) == 1]
    ytd_splits_map = load_splits_by_tx_ids(conn, ytd_split_ids, acct_names={})
    ytd_dist_share_px_fn = build_ytd_share_unit_price_resolver(
        conn, ytd_dist_rows, as_of_iso, split_ctx=split_ctx
    )

    cur_yr = int(as_of_iso[:4])
    eff_p1_by = int(p1_birth_year) if p1_birth_year is not None else (cur_yr - int(p1_age))
    eff_p2_by = int(p2_birth_year) if p2_birth_year is not None else (cur_yr - int(p2_age))
    p1_rmd_eligible = int(p1_age) >= get_rmd_start_age(eff_p1_by)
    p2_rmd_eligible = int(p2_age) >= get_rmd_start_age(eff_p2_by)

    rem_qcd_cap = {
        "person_1": float(LIMIT_QCD_PER_PERSON_2026),
        ACCOUNT_OWNER_PERSON_2: float(LIMIT_QCD_PER_PERSON_2026),
    }
    ytd_p1_rmd = 0.0
    ytd_p2_rmd = 0.0
    ytd_p1_emp_rmd = 0.0
    ytd_p2_emp_rmd = 0.0
    ytd_ben_rmd = 0.0
    ytd_p1_qcd = 0.0
    ytd_p2_qcd = 0.0
    ytd_ben_qcd = 0.0
    inelig_emp_qcd_ytd = 0.0
    under_age_qcd_ytd = 0.0
    over_cap_qcd_ytd = 0.0
    ytd_p1_non_rmd_trad = 0.0
    ytd_p2_non_rmd_trad = 0.0
    ytd_p1_roth_conv = 0.0
    ytd_p2_roth_conv = 0.0
    ytd_p1_sepp = 0.0
    ytd_p2_sepp = 0.0
    ben_rmd_by_aid: Dict[int, float] = {}
    ben_raw_qcd_by_aid: Dict[int, float] = {}
    ben_elig_qcd_by_aid: Dict[int, float] = {}

    for yr_r in ytd_dist_rows:
        aid_r = int(yr_r["account_id"])
        yr_aid_type = str(yr_r["account_type"] or "").strip().lower()
        yr_owner = resolve_effective_individual_owner(yr_r["owner"], has_partner)
        yr_is_inh = bool(yr_r["is_inherited"])
        yr_is_emp = bool(yr_r["is_employer_plan"]) and not yr_is_inh
        yr_owner_age = p2_age if yr_owner == ACCOUNT_OWNER_PERSON_2 else p1_age
        yr_dist = evaluate_retirement_distribution_row(
            yr_r,
            ytd_splits_map.get(int(yr_r["id"]), []),
            account_type=yr_aid_type,
            is_inherited=yr_is_inh,
            is_employer_plan=yr_is_emp,
            owner_age=yr_owner_age,
            share_unit_price_fn=ytd_dist_share_px_fn,
        )
        if yr_dist.rmd > 0.0:
            if yr_is_inh:
                ytd_ben_rmd += yr_dist.rmd
                ben_rmd_by_aid[aid_r] = ben_rmd_by_aid.get(aid_r, 0.0) + yr_dist.rmd
            elif yr_owner == ACCOUNT_OWNER_PERSON_2:
                ytd_p2_rmd += yr_dist.rmd
                if yr_is_emp:
                    ytd_p2_emp_rmd += yr_dist.rmd
            else:
                ytd_p1_rmd += yr_dist.rmd
                if yr_is_emp:
                    ytd_p1_emp_rmd += yr_dist.rmd

        if yr_dist.raw_qcd > 0.0:
            if yr_is_inh:
                ben_raw_qcd_by_aid[aid_r] = ben_raw_qcd_by_aid.get(aid_r, 0.0) + yr_dist.raw_qcd
            inelig_emp_qcd_ytd += yr_dist.ineligible_employer_qcd
            under_age_qcd_ytd += yr_dist.under_age_qcd

            cap_key = ACCOUNT_OWNER_PERSON_2 if yr_owner == ACCOUNT_OWNER_PERSON_2 else "person_1"
            allowed_qcd = min(yr_dist.eligible_qcd, rem_qcd_cap[cap_key])
            rem_qcd_cap[cap_key] = max(0.0, rem_qcd_cap[cap_key] - allowed_qcd)
            over_cap_qcd = max(0.0, yr_dist.eligible_qcd - allowed_qcd)
            over_cap_qcd_ytd += over_cap_qcd

            if allowed_qcd > 0.0:
                if yr_is_inh:
                    ytd_ben_qcd += allowed_qcd
                    ben_elig_qcd_by_aid[aid_r] = ben_elig_qcd_by_aid.get(aid_r, 0.0) + allowed_qcd
                elif yr_owner == ACCOUNT_OWNER_PERSON_2:
                    ytd_p2_qcd += allowed_qcd
                else:
                    ytd_p1_qcd += allowed_qcd

            taxable_reclass = (
                yr_dist.ineligible_employer_qcd + yr_dist.under_age_qcd + over_cap_qcd
            )
            if taxable_reclass > 0.0:
                if yr_is_inh:
                    ytd_ben_rmd += taxable_reclass
                    ben_rmd_by_aid[aid_r] = ben_rmd_by_aid.get(aid_r, 0.0) + taxable_reclass
                else:
                    is_rmd_elig_ow = (
                        p2_rmd_eligible if yr_owner == ACCOUNT_OWNER_PERSON_2 else p1_rmd_eligible
                    )
                    if is_rmd_elig_ow:
                        if yr_owner == ACCOUNT_OWNER_PERSON_2:
                            ytd_p2_rmd += taxable_reclass
                            if yr_is_emp:
                                ytd_p2_emp_rmd += taxable_reclass
                        else:
                            ytd_p1_rmd += taxable_reclass
                            if yr_is_emp:
                                ytd_p1_emp_rmd += taxable_reclass
                    else:
                        if yr_owner == ACCOUNT_OWNER_PERSON_2:
                            ytd_p2_non_rmd_trad += taxable_reclass
                        else:
                            ytd_p1_non_rmd_trad += taxable_reclass

        if yr_dist.roth_conversion > 0.0:
            if yr_owner == ACCOUNT_OWNER_PERSON_2:
                ytd_p2_roth_conv += yr_dist.roth_conversion
            else:
                ytd_p1_roth_conv += yr_dist.roth_conversion
        if yr_dist.sepp_distribution > 0.0:
            if yr_owner == ACCOUNT_OWNER_PERSON_2:
                ytd_p2_sepp += yr_dist.sepp_distribution
            else:
                ytd_p1_sepp += yr_dist.sepp_distribution

    return {
        DecumulationKeys.PERSON_1_RMD_WITHDRAWN_YTD: round(ytd_p1_rmd, 2),
        DecumulationKeys.PERSON_2_RMD_WITHDRAWN_YTD: round(ytd_p2_rmd, 2),
        "person_1_emp_rmd_withdrawn_ytd": round(ytd_p1_emp_rmd, 2),
        "person_2_emp_rmd_withdrawn_ytd": round(ytd_p2_emp_rmd, 2),
        DecumulationKeys.BENEFICIARY_RMD_WITHDRAWN_YTD: round(ytd_ben_rmd, 2),
        DecumulationKeys.RMD_WITHDRAWN_YTD: round(ytd_p1_rmd + ytd_p2_rmd + ytd_ben_rmd, 2),
        DecumulationKeys.PERSON_1_QCD_YTD: round(ytd_p1_qcd, 2),
        DecumulationKeys.PERSON_2_QCD_YTD: round(ytd_p2_qcd, 2),
        DecumulationKeys.BENEFICIARY_QCD_YTD: round(ytd_ben_qcd, 2),
        DecumulationKeys.QCD_YTD: round(ytd_p1_qcd + ytd_p2_qcd + ytd_ben_qcd, 2),
        "ineligible_employer_plan_qcd_ytd": round(inelig_emp_qcd_ytd, 2),
        "under_age_qcd_ytd": round(under_age_qcd_ytd, 2),
        "over_cap_qcd_ytd": round(over_cap_qcd_ytd, 2),
        "person_1_non_rmd_trad_withdrawn_ytd": round(ytd_p1_non_rmd_trad, 2),
        "person_2_non_rmd_trad_withdrawn_ytd": round(ytd_p2_non_rmd_trad, 2),
        DecumulationKeys.PERSON_1_ROTH_CONVERTED_YTD: round(ytd_p1_roth_conv, 2),
        DecumulationKeys.PERSON_2_ROTH_CONVERTED_YTD: round(ytd_p2_roth_conv, 2),
        DecumulationKeys.ROTH_CONVERTED_YTD: round(ytd_p1_roth_conv + ytd_p2_roth_conv, 2),
        DecumulationKeys.PERSON_1_SEPP_WITHDRAWN_YTD: round(ytd_p1_sepp, 2),
        DecumulationKeys.PERSON_2_SEPP_WITHDRAWN_YTD: round(ytd_p2_sepp, 2),
        DecumulationKeys.SEPP_WITHDRAWN_YTD: round(ytd_p1_sepp + ytd_p2_sepp, 2),
        "ben_rmd_by_aid": ben_rmd_by_aid,
        "ben_raw_qcd_by_aid": ben_raw_qcd_by_aid,
        "ben_elig_qcd_by_aid": ben_elig_qcd_by_aid,
    }


_ROTH_INTERNAL_YIELD_CATEGORIES: Set[str] = {
    "dividend", "dividends", "interest", "interest_income", "capital_gain", "capital_gains",
}
_ROTH_INTERNAL_FEE_CATEGORIES: Set[str] = {"fee", "advisory_fee", "account_fee", "commission"}


def _reconstruct_personal_roth_basis_and_conversions(
    conn: sqlite3.Connection,
    all_accounts: Sequence[Mapping[str, Any]],
    today_iso: str,
    roth_only_bal_rounded: float,
) -> Tuple[float, List[List[Any]]]:
    """Reconstructs personal `roth_contribution_basis` and `< 5`-yr `initial_unseasoned_conversions` (Form 8606)."""
    personal_roth_ids = {
        int(a["id"]) for a in all_accounts
        if str(a.get("account_type") or "").strip().lower() == ACCOUNT_TYPE_ROTH and not bool(a.get("is_inherited", False))
    }
    if not personal_roth_ids or roth_only_bal_rounded <= 0.0:
        return 0.0, []
    personal_trad_ids = {
        int(a["id"]) for a in all_accounts
        if str(a.get("account_type") or "").strip().lower() == ACCOUNT_TYPE_TRADITIONAL and not bool(a.get("is_inherited", False))
    }
    query_ids = sorted(personal_roth_ids | personal_trad_ids)
    ph = ",".join("?" for _ in query_ids)
    tx_rows = conn.execute(
        f"""
        SELECT id, is_split, account_id, posted_date, tx_type, amount, category,
               ticker, shares_delta, price_per_share, cost_basis_delta, fee, transfer_account_id, transfer_tx_id
        FROM transactions
        WHERE account_id IN ({ph}) AND COALESCE(reconcile_status, 'active') != 'superseded' AND SUBSTR(posted_date, 1, 10) <= ?
        ORDER BY SUBSTR(posted_date, 1, 10) ASC, id ASC
        """,
        [*query_ids, today_iso],
    ).fetchall()
    if not tx_rows:
        return 0.0, []

    split_ids = [int(r["id"]) for r in tx_rows if int(r["is_split"] or 0) == 1]
    splits_by_tx = load_splits_by_tx_ids(conn, split_ids, acct_names={}) if split_ids else {}
    share_px_fn = build_ytd_share_unit_price_resolver(
        conn, [r for r in tx_rows if int(r["account_id"]) in personal_roth_ids], today_iso
    )
    tx_aid_by_id = {int(r["id"]): int(r["account_id"]) for r in tx_rows}
    seasoned_basis = 0.0
    unseasoned_q: List[List[float]] = []
    seen_conv_tx_ids: Set[int] = set()

    def _mature_up_to(tx_yr: int) -> None:
        nonlocal seasoned_basis, unseasoned_q
        kept: List[List[float]] = []
        for entry in unseasoned_q:
            if (tx_yr - int(entry[0])) >= 5:
                seasoned_basis += entry[1]
            elif entry[1] > 1e-9:
                kept.append(entry)
        unseasoned_q = kept

    def _add_conv(tx_yr: int, amt: float) -> None:
        if amt > 1e-9:
            if unseasoned_q and int(unseasoned_q[-1][0]) == tx_yr:
                unseasoned_q[-1][1] += amt
            else:
                unseasoned_q.append([float(tx_yr), amt])

    def _drain_dist(dist_amt: float) -> None:
        nonlocal seasoned_basis, unseasoned_q
        rem = max(0.0, dist_amt)
        d_s = min(seasoned_basis, rem)
        seasoned_basis = max(0.0, seasoned_basis - d_s)
        rem -= d_s
        for entry in unseasoned_q:
            if rem <= 1e-9:
                break
            take = min(entry[1], rem)
            entry[1] = max(0.0, entry[1] - take)
            rem -= take
        unseasoned_q = [e for e in unseasoned_q if e[1] > 1e-9]

    for r in tx_rows:
        r_id, aid = int(r["id"]), int(r["account_id"])
        dt_s = str(r["posted_date"])[:10]
        if len(dt_s) < 4 or not dt_s[:4].isdigit():
            continue
        tx_yr = int(dt_s[:4])
        _mature_up_to(tx_yr)
        peer_tx_id = int(r["transfer_tx_id"]) if r["transfer_tx_id"] is not None else None
        peer_aid = (
            int(r["transfer_account_id"]) if r["transfer_account_id"] is not None
            else (tx_aid_by_id.get(peer_tx_id) if peer_tx_id is not None else None)
        )
        if aid in personal_trad_ids:
            if r_id not in seen_conv_tx_ids and peer_tx_id is not None and peer_aid in personal_roth_ids:
                r_amt_t, r_sh_t = float(r["amount"] or 0.0), float(r["shares_delta"] or 0.0)
                conv_v = abs(r_amt_t) if r_amt_t < 0.0 else (abs(r_sh_t) * float(r["price_per_share"] or 0.0) if r_sh_t < 0.0 else 0.0)
                if conv_v > 1e-9:
                    seen_conv_tx_ids.update((r_id, peer_tx_id))
                    _add_conv(tx_yr, conv_v)
            continue
        if r_id in seen_conv_tx_ids or peer_aid in personal_roth_ids:
            continue
        r_type = str(r["tx_type"] or "").strip().lower()
        if r_type in (SECURITY_TX_TYPES - {TX_TYPE_SHARES_IN, TX_TYPE_SHARES_OUT}) or r_type == TX_TYPE_BALANCE_ADJUSTMENT:
            continue
        if int(r["is_split"] or 0) == 1:
            for sp in splits_by_tx.get(r_id, ()):
                sp_peer = int(sp["transfer_account_id"]) if sp.get("transfer_account_id") is not None else None
                if sp_peer in personal_roth_ids:
                    continue
                sp_amt, sp_cat = float(sp["amount"] or 0.0), str(sp["category"] or "").strip().lower()
                if sp_amt > 1e-9 and sp_cat not in _ROTH_INTERNAL_YIELD_CATEGORIES:
                    if sp_cat == "roth_conversion" or sp_peer in personal_trad_ids:
                        _add_conv(tx_yr, sp_amt)
                    else:
                        seasoned_basis += sp_amt
                elif sp_amt < -1e-9 and sp_cat not in _ROTH_INTERNAL_FEE_CATEGORIES:
                    _drain_dist(abs(sp_amt))
            continue
        r_cat, r_amt, r_sh = str(r["category"] or "").strip().lower(), float(r["amount"] or 0.0), float(r["shares_delta"] or 0.0)
        is_conv = (r_cat == "roth_conversion") or (peer_aid in personal_trad_ids)
        if r_type == TX_TYPE_SHARES_IN and r_sh > 1e-9:
            cb_d = float(r["cost_basis_delta"] or 0.0)
            in_val = cb_d if (cb_d > 0.0 and not is_conv) else (r_sh * share_px_fn(r))
            if in_val > 1e-9:
                if is_conv:
                    seen_conv_tx_ids.add(r_id)
                    if peer_tx_id is not None:
                        seen_conv_tx_ids.add(peer_tx_id)
                    _add_conv(tx_yr, in_val)
                else:
                    seasoned_basis += in_val
        elif r_type == TX_TYPE_SHARES_OUT and r_sh < -1e-9:
            _drain_dist(abs(r_sh) * share_px_fn(r))
        elif r_amt > 1e-9:
            if r_cat in _ROTH_INTERNAL_YIELD_CATEGORIES and not is_conv and r_type != TX_TYPE_OPENING_CASH:
                continue
            if is_conv:
                seen_conv_tx_ids.add(r_id)
                if peer_tx_id is not None:
                    seen_conv_tx_ids.add(peer_tx_id)
                _add_conv(tx_yr, r_amt)
            else:
                seasoned_basis += r_amt
        elif r_amt < -1e-9 and r_cat not in _ROTH_INTERNAL_FEE_CATEGORIES:
            _drain_dist(abs(r_amt))

    cur_cal_yr = int(today_iso[:4])
    _mature_up_to(cur_cal_yr)
    by_yr: Dict[int, float] = {}
    for entry in unseasoned_q:
        yr_k = int(entry[0])
        if 0 <= (cur_cal_yr - yr_k) < 5 and entry[1] > 1e-9:
            by_yr[yr_k] = by_yr.get(yr_k, 0.0) + entry[1]
    roth_basis_clamped = round(min(roth_only_bal_rounded, max(0.0, seasoned_basis)), 2)
    rem_cap = max(0.0, round(roth_only_bal_rounded - roth_basis_clamped, 2))
    unseasoned_out: List[List[Any]] = []
    for yr_k in sorted(by_yr.keys()):
        if rem_cap <= 1e-4:
            break
        slot_amt = round(min(rem_cap, by_yr[yr_k]), 2)
        if slot_amt > 0.0:
            unseasoned_out.append([int(yr_k), slot_amt])
            rem_cap = max(0.0, round(rem_cap - slot_amt, 2))
    return roth_basis_clamped, unseasoned_out


def compute_portfolio_buckets(
    db_path: Optional[Union[str, Path]] = None,
    as_of_date: Optional[str] = None,
    *,
    ledger: Optional[Dict[str, Any]] = None,
    profile: Optional[Dict[str, Any]] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Computes live Today-scoped (`posted_date <= today_iso`) mark-to-market balances across all active
    accounts strictly from their unified `transactions` registers, plus `upcoming_summary` telemetry:
      - trad_bal, roth_bal, taxable_bal, cash_bal, hsa_bal, other_asset_bal, liability_bal,
        liquid_net_worth, total_net_worth
      - person_1_trad_bal, person_2_trad_bal, younger_spouse_trad_share (for 2-person RMD math)
      - taxable_basis_total & taxable_basis_pct (clamped to `[0.0, 100.0]`)
      - Per-bucket and overall Stock / Bond / Cash percentages summing to 100%
      - Derived active `positions` list, `actual_register_weights`, normalized `invested_weights`,
        and `upcoming_summary` for future-dated (`posted_date > today_iso`) register entries
    """
    profile = profile if profile is not None else get_user_profile(db_path=db_path, now_utc=now_utc)
    user_tz = str(profile.get(DecumulationKeys.USER_TIMEZONE) or "America/New_York")
    ledger = (
        ledger
        if (ledger is not None and as_of_date is None)
        else compute_account_ledgers(db_path=db_path, as_of_date=as_of_date, now_utc=now_utc)
    )
    today_iso = str(ledger.get("as_of_date") or user_today(user_tz, now_utc).isoformat())[:10]
    all_accounts = ledger["accounts"]
    active_accounts = [a for a in all_accounts if not a.get("is_closed", False)]
    closed_account_count = len(all_accounts) - len(active_accounts)
    active_positions = [p for p in ledger["positions"] if not p.get("is_closed", False)]

    trad_bal = 0.0
    person_1_trad_bal = 0.0
    person_2_trad_bal = 0.0
    beneficiary_trad_bal = 0.0
    beneficiary_roth_bal = 0.0
    roth_bal = 0.0
    hsa_bal = 0.0
    taxable_bal = 0.0
    taxable_basis_sum = 0.0
    cash_bal = 0.0
    other_asset_bal = 0.0
    liability_bal = 0.0

    class_totals = {ASSET_CLASS_STOCK: 0.0, ASSET_CLASS_BOND: 0.0, ASSET_CLASS_CASH: 0.0}
    bucket_class_totals: Dict[str, Dict[str, float]] = {
        DecumulationKeys.TRADITIONAL: {
            ASSET_CLASS_STOCK: 0.0,
            ASSET_CLASS_BOND: 0.0,
            ASSET_CLASS_CASH: 0.0,
        },
        DecumulationKeys.ROTH: {
            ASSET_CLASS_STOCK: 0.0,
            ASSET_CLASS_BOND: 0.0,
            ASSET_CLASS_CASH: 0.0,
        },
        DecumulationKeys.TAXABLE: {
            ASSET_CLASS_STOCK: 0.0,
            ASSET_CLASS_BOND: 0.0,
            ASSET_CLASS_CASH: 0.0,
        },
        DecumulationKeys.CASH: {
            ASSET_CLASS_STOCK: 0.0,
            ASSET_CLASS_BOND: 0.0,
            ASSET_CLASS_CASH: 0.0,
        },
    }
    ticker_totals: Dict[str, float] = {}
    ticker_class_map: Dict[str, str] = {}

    norm_fs = normalize_filing_status(
        str(profile.get(DecumulationKeys.FILING_STATUS, FILING_STATUS_MARRIED_JOINT))
    )
    has_partner = resolve_effective_has_partner(
        norm_fs, profile.get(DecumulationKeys.HAS_PARTNER, True)
    )
    p1_age = int(profile.get(DecumulationKeys.AGE, 48))
    p2_age = int(profile.get(DecumulationKeys.SPOUSE_AGE, p1_age)) if has_partner else p1_age

    # 1. Aggregate security positions derived from each active account's register
    for p in active_positions:
        mkt_val = float(p["market_value"])
        if mkt_val <= 0.0:
            continue
        acct_type = str(p["account_type"])
        owner = resolve_effective_individual_owner(p.get("owner"), has_partner)
        is_inh = bool(p.get("is_inherited", False))
        sym = str(p["ticker"]).upper()
        asset_cls = str(p["asset_class"])
        basis = float(p["cost_basis_total"])

        if acct_type == ACCOUNT_TYPE_OTHER_ASSET or acct_type in LIABILITY_ACCOUNT_TYPES:
            other_asset_bal += mkt_val
            continue

        class_totals[asset_cls] = class_totals.get(asset_cls, 0.0) + mkt_val
        ticker_totals[sym] = ticker_totals.get(sym, 0.0) + mkt_val
        ticker_class_map[sym] = asset_cls

        if acct_type == ACCOUNT_TYPE_TRADITIONAL:
            trad_bal += mkt_val
            if is_inh:
                beneficiary_trad_bal += mkt_val
            elif owner == ACCOUNT_OWNER_PERSON_2:
                person_2_trad_bal += mkt_val
            else:
                person_1_trad_bal += mkt_val
            bucket_class_totals[DecumulationKeys.TRADITIONAL][asset_cls] += mkt_val
        elif acct_type == ACCOUNT_TYPE_ROTH:
            roth_bal += mkt_val
            if is_inh:
                beneficiary_roth_bal += mkt_val
            bucket_class_totals[DecumulationKeys.ROTH][asset_cls] += mkt_val
        elif acct_type == ACCOUNT_TYPE_HSA:
            hsa_bal += mkt_val
            roth_bal += mkt_val
            bucket_class_totals[DecumulationKeys.ROTH][asset_cls] += mkt_val
        elif acct_type == ACCOUNT_TYPE_TAXABLE:
            taxable_bal += mkt_val
            taxable_basis_sum += basis
            bucket_class_totals[DecumulationKeys.TAXABLE][asset_cls] += mkt_val
        elif acct_type in CASH_ACCOUNT_TYPES:
            cash_bal += mkt_val
            bucket_class_totals[DecumulationKeys.CASH][asset_cls] += mkt_val

    # 2. Aggregate uninvested register cash (`cash_balance`) in each active account
    for acct in active_accounts:
        acct_cash = float(acct["cash_balance"])
        acct_type = str(acct["account_type"])
        owner = resolve_effective_individual_owner(acct.get("owner"), has_partner)
        is_inh = bool(acct.get("is_inherited", False))

        if acct_type == ACCOUNT_TYPE_OTHER_ASSET:
            other_asset_bal += acct_cash
            continue
        if acct_cash < 0.0:
            liability_bal += acct_cash
            continue
        if acct_cash <= 0.0:
            continue

        class_totals[ASSET_CLASS_CASH] += acct_cash
        ticker_totals["CASH"] = ticker_totals.get("CASH", 0.0) + acct_cash

        if acct_type == ACCOUNT_TYPE_TRADITIONAL:
            trad_bal += acct_cash
            if is_inh:
                beneficiary_trad_bal += acct_cash
            elif owner == ACCOUNT_OWNER_PERSON_2:
                person_2_trad_bal += acct_cash
            else:
                person_1_trad_bal += acct_cash
            bucket_class_totals[DecumulationKeys.TRADITIONAL][ASSET_CLASS_CASH] += acct_cash
        elif acct_type == ACCOUNT_TYPE_ROTH:
            roth_bal += acct_cash
            if is_inh:
                beneficiary_roth_bal += acct_cash
            bucket_class_totals[DecumulationKeys.ROTH][ASSET_CLASS_CASH] += acct_cash
        elif acct_type == ACCOUNT_TYPE_HSA:
            hsa_bal += acct_cash
            roth_bal += acct_cash
            bucket_class_totals[DecumulationKeys.ROTH][ASSET_CLASS_CASH] += acct_cash
        elif acct_type == ACCOUNT_TYPE_TAXABLE:
            taxable_bal += acct_cash
            taxable_basis_sum += acct_cash
            bucket_class_totals[DecumulationKeys.TAXABLE][ASSET_CLASS_CASH] += acct_cash
        elif acct_type in CASH_ACCOUNT_TYPES or acct_type in LIABILITY_ACCOUNT_TYPES:
            cash_bal += acct_cash
            bucket_class_totals[DecumulationKeys.CASH][ASSET_CLASS_CASH] += acct_cash

    clamped_taxable_basis = min(taxable_bal, max(0.0, taxable_basis_sum))
    liquid_net_worth = trad_bal + roth_bal + taxable_bal + cash_bal
    total_net_worth = liquid_net_worth + other_asset_bal + liability_bal
    taxable_basis_pct = (
        min(100.0, max(0.0, (clamped_taxable_basis / taxable_bal) * 100.0))
        if taxable_bal > 0.0
        else 100.0
    )

    personal_trad_bal = person_1_trad_bal + person_2_trad_bal
    if not has_partner or personal_trad_bal <= 0.0:
        younger_spouse_trad_share = 0.0
    else:
        younger_spouse_trad_share = round(
            min(1.0, max(0.0, person_2_trad_bal / personal_trad_bal)), 6
        )

    def _pct_split(d: Dict[str, float]) -> Dict[str, float]:
        tot = sum(d.values())
        if tot <= 0.0:
            return {
                DecumulationKeys.STOCK_PCT: 0.0,
                DecumulationKeys.BOND_PCT: 0.0,
                DecumulationKeys.CASH_PCT: 100.0,
            }
        return {
            DecumulationKeys.STOCK_PCT: round((d[ASSET_CLASS_STOCK] / tot) * 100.0, 2),
            DecumulationKeys.BOND_PCT: round((d[ASSET_CLASS_BOND] / tot) * 100.0, 2),
            DecumulationKeys.CASH_PCT: round((d[ASSET_CLASS_CASH] / tot) * 100.0, 2),
        }

    non_cash_tickers = [t for t, v in ticker_totals.items() if t != "CASH" and v > 0.0]
    backtestable_tickers: Set[str] = set()
    if non_cash_tickers:
        seed_offline_market_data_if_available(
            db_path=db_path,
            extra_tickers=sorted({"VTI", *non_cash_tickers}),
        )

        with get_db_connection(db_path=db_path, write=False) as conn:
            vti_stat = conn.execute(
                "SELECT MAX(price_date) AS max_dt FROM market_prices WHERE ticker = 'VTI' AND COALESCE(source, 'eod') = 'eod'"
            ).fetchone()

        cutoff_dt = ""
        if vti_stat and vti_stat["max_dt"]:
            max_vti_dt = datetime.strptime(str(vti_stat["max_dt"])[:10], "%Y-%m-%d").date()
            cutoff_dt = (max_vti_dt - timedelta(days=60)).isoformat()

        placeholders = ",".join("?" for _ in non_cash_tickers)
        with get_db_connection(db_path=db_path, write=False) as conn:
            stat_rows = conn.execute(
                f"""
                SELECT ticker, COUNT(*) AS cnt, MAX(price_date) AS max_dt
                FROM market_prices
                WHERE COALESCE(source, 'eod') = 'eod'
                  AND ticker IN ({placeholders})
                GROUP BY ticker
                """,
                non_cash_tickers,
            ).fetchall()
        for sr in stat_rows:
            if int(sr["cnt"]) >= 30 and (not cutoff_dt or str(sr["max_dt"]) >= cutoff_dt):
                backtestable_tickers.add(str(sr["ticker"]).upper())

    invested_weights = _compute_proxy_invested_weights(
        ticker_totals, ticker_class_map, backtestable_tickers
    )

    ticker_dollars: Dict[str, float] = {t: round(v, 2) for t, v in sorted(ticker_totals.items()) if v > 0.0}
    actual_register_weights: Dict[str, float] = (
        {t: round((v / liquid_net_worth) * 100.0, 2) for t, v in ticker_dollars.items()}
        if liquid_net_worth > 0.0
        else {}
    )

    # Compute IRC §401(a)(9) prior-year-end (Dec 31) balances for personal Traditional accounts
    # (aggregated per owner) and individual Beneficiary (Inherited) Traditional/Roth IRAs
    any_employer_plan_flagged = any(
        not bool(a.get("is_inherited", False))
        and bool(a.get("is_employer_plan", False))
        and str(a["account_type"]) in INHERITABLE_ACCOUNT_TYPES
        for a in active_accounts
    )
    derived_p1_employer_plan_bal = 0.0
    derived_p2_employer_plan_bal = 0.0
    person_1_ira_qcd_eligible_bal = 0.0
    person_2_ira_qcd_eligible_bal = 0.0
    for a in active_accounts:
        if (
            not bool(a.get("is_inherited", False))
            and str(a["account_type"]) == ACCOUNT_TYPE_TRADITIONAL
        ):
            acct_bal_t = max(0.0, float(a["total_balance"]))
            owner_t = resolve_effective_individual_owner(a.get("owner"), has_partner)
            if bool(a.get("is_employer_plan", False)):
                if owner_t == ACCOUNT_OWNER_PERSON_2:
                    derived_p2_employer_plan_bal += acct_bal_t
                else:
                    derived_p1_employer_plan_bal += acct_bal_t
            else:
                if owner_t == ACCOUNT_OWNER_PERSON_2:
                    person_2_ira_qcd_eligible_bal += acct_bal_t
                else:
                    person_1_ira_qcd_eligible_bal += acct_bal_t

    prior_p1_trad = 0.0
    prior_p2_trad = 0.0
    prior_p1_employer_plan_bal = 0.0
    prior_p2_employer_plan_bal = 0.0
    beneficiary_accounts: List[Dict[str, Any]] = []
    rmd_scope_accts = [
        a
        for a in all_accounts
        if str(a["account_type"]) == ACCOUNT_TYPE_TRADITIONAL
        or (str(a["account_type"]) == ACCOUNT_TYPE_ROTH and bool(a.get("is_inherited", False)))
    ]
    if rmd_scope_accts:
        cur_year = int(today_iso[:4])
        prior_dec31 = f"{cur_year - 1}-12-31"
        ytd_start = f"{cur_year}-01-01"
        trad_ids = [int(a["id"]) for a in rmd_scope_accts]
        ph_ids = ",".join("?" for _ in trad_ids)
        with get_db_connection(db_path=db_path, write=False) as conn:
            trad_tx_rows = conn.execute(
                f"""
                SELECT id, is_split, account_id, posted_date, tx_type, amount, category,
                       ticker, shares_delta, price_per_share, cost_basis_delta, fee,
                       transfer_account_id, transfer_tx_id, entry_source
                FROM transactions
                WHERE account_id IN ({ph_ids})
                  AND COALESCE(reconcile_status, 'active') != 'superseded'
                ORDER BY account_id ASC, posted_date ASC, id ASC
                """,
                trad_ids,
            ).fetchall()
            trad_split_ids = [int(r["id"]) for r in trad_tx_rows if int(r["is_split"] or 0) == 1]
            trad_splits_by_tx = load_splits_by_tx_ids(conn, trad_split_ids, acct_names={})

        p1_age_b = (
            cur_year - int(profile["birth_year"])
            if profile.get("birth_year") is not None
            else p1_age
        )
        p2_age_b = (
            (
                cur_year - int(profile["spouse_birth_year"])
                if profile.get("spouse_birth_year") is not None
                else p2_age
            )
            if has_partner
            else p1_age_b
        )

        txs_by_aid: Dict[int, List[sqlite3.Row]] = {aid: [] for aid in trad_ids}
        for r in trad_tx_rows:
            txs_by_aid[int(r["account_id"])].append(r)

        acct_meta_by_id: Dict[int, Dict[str, Any]] = {
            int(a["id"]): {
                "owner": resolve_effective_individual_owner(a.get("owner"), has_partner),
                "account_type": str(a.get("account_type") or "").strip().lower(),
                "is_inherited": bool(a.get("is_inherited", False)),
                "is_employer_plan": bool(a.get("is_employer_plan", False)),
                "is_closed": bool(a.get("is_closed", False)),
            }
            for a in rmd_scope_accts
        }
        tx_acct_by_id: Dict[int, int] = {
            int(r["id"]): int(r["account_id"]) for r in trad_tx_rows
        }
        has_prior_rows_by_aid: Dict[int, bool] = {
            aid: any(str(r["posted_date"])[:10] <= prior_dec31 for r in rows_a)
            for aid, rows_a in txs_by_aid.items()
        }
        has_prior_rows_for_owner_scope: Set[Tuple[str, bool]] = {
            (acct_meta_by_id[aid]["owner"], acct_meta_by_id[aid]["is_inherited"])
            for aid, has_pr in has_prior_rows_by_aid.items()
            if has_pr
        }
        has_day0_anchor_any_state_by_aid: Dict[int, bool] = {}
        for aid, rows_a in txs_by_aid.items():
            if has_prior_rows_by_aid[aid]:
                has_day0_anchor_any_state_by_aid[aid] = False
            else:
                raw_day0 = any(
                    str(r["posted_date"])[:10] <= today_iso
                    and (
                        (
                            str(r["tx_type"] or "").strip().lower() == TX_TYPE_OPENING_CASH
                            and float(r["amount"] or 0.0) > 1e-9
                        )
                        or (
                            str(r["tx_type"] or "").strip().lower() == TX_TYPE_SHARES_IN
                            and str(r["entry_source"] or "").strip().lower() != ENTRY_SOURCE_DOWNLOADED
                            and str(r["category"] or "").strip().lower() == "opening"
                            and float(r["shares_delta"] or 0.0) > 1e-9
                        )
                    )
                    for r in rows_a
                )
                has_day0_anchor_any_state_by_aid[aid] = raw_day0

        shares_out_dates_by_key: Dict[Tuple[str, bool, str], List[Tuple[int, date, bool]]] = {}
        paired_xfer_dates_by_dest: Dict[Tuple[str, bool, int], List[Tuple[int, date, bool]]] = {}
        for src_aid, rows_src in txs_by_aid.items():
            src_has_pr = has_prior_rows_by_aid[src_aid]
            src_has_d0 = has_day0_anchor_any_state_by_aid[src_aid]
            if not (src_has_pr or src_has_d0):
                continue
            src_meta = acct_meta_by_id[src_aid]
            src_key = (src_meta["owner"], src_meta["is_inherited"])
            for r in rows_src:
                p_dt_s = str(r["posted_date"])[:10]
                if p_dt_s <= prior_dec31 or p_dt_s > today_iso:
                    continue
                try:
                    dt_src = date.fromisoformat(p_dt_s)
                except ValueError:
                    continue
                r_type = str(r["tx_type"] or "").strip().lower()
                sym = str(r["ticker"] or "").strip().upper()
                if (
                    r_type == TX_TYPE_SHARES_OUT
                    and float(r["shares_delta"] or 0.0) < -1e-9
                    and sym
                    and sym != "CASH"
                ):
                    shares_out_dates_by_key.setdefault(
                        (src_key[0], src_key[1], sym), []
                    ).append((src_aid, dt_src, src_has_pr))
                elif r_type == TX_TYPE_TRANSFER and float(r["amount"] or 0.0) < -1e-9:
                    dest_aid = r["transfer_account_id"]
                    if dest_aid is not None:
                        paired_xfer_dates_by_dest.setdefault(
                            (src_key[0], src_key[1], int(dest_aid)), []
                        ).append((src_aid, dt_src, src_has_pr))

        rollover_shares_in_ids: Set[int] = set()
        rollover_from_day0_ids: Set[int] = set()
        for aid, rows_a in txs_by_aid.items():
            if has_prior_rows_by_aid[aid]:
                continue
            dest_meta = acct_meta_by_id[aid]
            d_owner = dest_meta["owner"]
            d_inh = dest_meta["is_inherited"]
            for r in rows_a:
                p_dt_s = str(r["posted_date"])[:10]
                if p_dt_s <= prior_dec31 or p_dt_s > today_iso:
                    continue
                r_id = int(r["id"])
                r_type = str(r["tx_type"] or "").strip().lower()
                r_cat = str(r["category"] or "").strip().lower()
                r_sh = float(r["shares_delta"] or 0.0)
                r_amt = float(r["amount"] or 0.0)
                r_src = str(r["entry_source"] or "").strip().lower()
                try:
                    dt_in = date.fromisoformat(p_dt_s)
                except ValueError:
                    dt_in = None

                if r_type == TX_TYPE_SHARES_IN and r_sh > 1e-9 and r_cat in (
                    "opening",
                    "transfer",
                ):
                    sym = str(r["ticker"] or "").strip().upper()
                    out_cands = [
                        src_pr
                        for src_aid, dt_out, src_pr in shares_out_dates_by_key.get(
                            (d_owner, d_inh, sym), []
                        )
                        if src_aid != aid and dt_in is not None and abs((dt_in - dt_out).days) <= 30
                    ]
                    xfer_cands = [
                        src_pr
                        for src_aid, dt_out, src_pr in paired_xfer_dates_by_dest.get(
                            (d_owner, d_inh, aid), []
                        )
                        if src_aid != aid and dt_in is not None and abs((dt_in - dt_out).days) <= 30
                    ]
                    all_cands = out_cands + xfer_cands
                    if any(all_cands):
                        rollover_shares_in_ids.add(r_id)
                    elif all_cands:
                        rollover_from_day0_ids.add(r_id)
                    elif r_src == ENTRY_SOURCE_DOWNLOADED and r_cat == "opening":
                        rollover_shares_in_ids.add(r_id)
                    elif (
                        r_cat == "transfer"
                        and r_src != ENTRY_SOURCE_DOWNLOADED
                        and (d_owner, d_inh) not in has_prior_rows_for_owner_scope
                    ):
                        rollover_from_day0_ids.add(r_id)
                elif r_amt > 1e-9 and (
                    r_type == TX_TYPE_TRANSFER or r["transfer_account_id"] is not None or r["transfer_tx_id"] is not None
                ):
                    src_aid_xfer: Optional[int] = (
                        int(r["transfer_account_id"])
                        if r["transfer_account_id"] is not None
                        else (
                            tx_acct_by_id.get(int(r["transfer_tx_id"]))
                            if r["transfer_tx_id"] is not None
                            else None
                        )
                    )
                    if src_aid_xfer is not None and src_aid_xfer in acct_meta_by_id:
                        s_meta = acct_meta_by_id[src_aid_xfer]
                        if (
                            s_meta["owner"] == d_owner
                            and s_meta["is_inherited"] == d_inh
                            and s_meta["account_type"] == dest_meta["account_type"]
                            and not has_prior_rows_by_aid[src_aid_xfer]
                            and has_day0_anchor_any_state_by_aid[src_aid_xfer]
                        ):
                            rollover_from_day0_ids.add(r_id)

        dec31_syms: Set[str] = set()
        ytd_shares_in_syms: Set[str] = set()
        for r in trad_tx_rows:
            sym = str(r["ticker"] or "").strip().upper()
            p_dt_s = str(r["posted_date"])[:10]
            if sym and sym != "CASH":
                if p_dt_s <= prior_dec31:
                    dec31_syms.add(sym)
                elif p_dt_s <= today_iso:
                    r_tx_t = str(r["tx_type"] or "").strip().lower()
                    r_sh_d = float(r["shares_delta"] or 0.0)
                    if (
                        r_tx_t == TX_TYPE_SHARES_IN
                        and r_sh_d > 1e-9
                        and (
                            int(r["id"]) in rollover_shares_in_ids
                            or str(r["category"] or "").strip().lower() != "opening"
                        )
                    ) or (r_tx_t == TX_TYPE_SHARES_OUT and r_sh_d < -1e-9):
                        ytd_shares_in_syms.add(sym)

        prices_dec31: Dict[str, Tuple[float, str, bool]] = {}
        with get_db_connection(db_path=db_path, write=False) as conn:
            dec31_split_ctx = build_split_valuation_context(
                conn, trad_tx_rows, sorted(dec31_syms | ytd_shares_in_syms)
            )
            if dec31_syms:
                sym_list = sorted(dec31_syms)
                ph_syms = ",".join("?" for _ in sym_list)
                px_rows = conn.execute(
                    f"""
                    SELECT mp.ticker, mp.price_date, mp.close_price
                    FROM market_prices mp
                    INNER JOIN (
                        SELECT ticker, MAX(price_date) AS max_dt
                        FROM market_prices
                        WHERE ticker IN ({ph_syms}) AND price_date <= ? AND close_price > 0.0
                        GROUP BY ticker
                    ) sub ON mp.ticker = sub.ticker AND mp.price_date = sub.max_dt
                    """,
                    [*sym_list, prior_dec31],
                ).fetchall()
                for pr in px_rows:
                    prices_dec31[str(pr["ticker"]).upper()] = (
                        float(pr["close_price"]),
                        str(pr["price_date"])[:10],
                        True,
                    )

                missing_syms = [s for s in sym_list if s not in prices_dec31]
                if missing_syms:
                    ph_miss = ",".join("?" for _ in missing_syms)
                    tx_px_rows = conn.execute(
                        f"""
                        SELECT UPPER(TRIM(ticker)) AS sym, SUBSTR(posted_date, 1, 10) AS dt_str, price_per_share
                        FROM transactions
                        WHERE UPPER(TRIM(ticker)) IN ({ph_miss})
                          AND COALESCE(reconcile_status, 'active') != 'superseded'
                          AND COALESCE(price_per_share, 0.0) > 0.0
                        ORDER BY dt_str ASC, id ASC
                        """,
                        missing_syms,
                    ).fetchall()
                    prior_trade_px: Dict[str, Tuple[float, str]] = {}
                    earliest_post_trade_px: Dict[str, Tuple[float, str]] = {}
                    for tr_px in tx_px_rows:
                        s_key = str(tr_px["sym"])
                        dt_s = str(tr_px["dt_str"])[:10]
                        px_v = float(tr_px["price_per_share"])
                        if dt_s <= prior_dec31:
                            prior_trade_px[s_key] = (px_v, dt_s)
                        elif s_key not in earliest_post_trade_px:
                            earliest_post_trade_px[s_key] = (px_v, dt_s)
                    for s_key in missing_syms:
                        if s_key in prior_trade_px:
                            prices_dec31[s_key] = (
                                prior_trade_px[s_key][0],
                                prior_trade_px[s_key][1],
                                False,
                            )
                        elif s_key in earliest_post_trade_px:
                            prices_dec31[s_key] = (
                                earliest_post_trade_px[s_key][0],
                                earliest_post_trade_px[s_key][1],
                                False,
                            )

                    still_missing = [s for s in missing_syms if s not in prices_dec31]
                    if still_missing:
                        ph_still = ",".join("?" for _ in still_missing)
                        early_mp_rows = conn.execute(
                            f"""
                            SELECT mp.ticker, mp.price_date, mp.close_price
                            FROM market_prices mp
                            INNER JOIN (
                                SELECT ticker, MIN(price_date) AS min_dt
                                FROM market_prices
                                WHERE ticker IN ({ph_still}) AND close_price > 0.0
                                GROUP BY ticker
                            ) sub ON mp.ticker = sub.ticker AND mp.price_date = sub.min_dt
                            """,
                            still_missing,
                        ).fetchall()
                        for emp in early_mp_rows:
                            prices_dec31[str(emp["ticker"]).upper()] = (
                                float(emp["close_price"]),
                                str(emp["price_date"])[:10],
                                True,
                            )

            _resolve_ytd_shares_in_unit_price = build_ytd_share_unit_price_resolver(
                conn,
                [
                    r
                    for r in trad_tx_rows
                    if str(r["posted_date"])[:10] > prior_dec31
                    and str(r["posted_date"])[:10] <= today_iso
                ],
                today_iso,
                split_ctx=dec31_split_ctx,
            )

        for acct in rmd_scope_accts:
            aid = int(acct["id"])
            owner = resolve_effective_individual_owner(acct.get("owner"), has_partner)
            acct_type_s = str(acct.get("account_type") or "").strip().lower()
            is_inh = bool(acct.get("is_inherited", False))
            is_emp_acct = bool(acct.get("is_employer_plan", False)) and not is_inh
            is_closed_acct = bool(acct.get("is_closed", False))
            owner_age_acct = p2_age_b if owner == ACCOUNT_OWNER_PERSON_2 else p1_age_b
            rows_a = txs_by_aid.get(aid, [])
            has_prior_rows = any(str(r["posted_date"])[:10] <= prior_dec31 for r in rows_a)
            if has_prior_rows:
                cash_dec31 = 0.0
                sh_dec31: Dict[str, float] = {}
                for r in rows_a:
                    if str(r["posted_date"])[:10] > prior_dec31:
                        continue
                    cash_dec31 += float(r["amount"] or 0.0)
                    sym = str(r["ticker"] or "").strip().upper()
                    if sym and sym != "CASH":
                        sh_dec31[sym] = sh_dec31.get(sym, 0.0) + float(r["shares_delta"] or 0.0)
                inv_dec31 = 0.0
                for sym, sh in sh_dec31.items():
                    if sh <= 1e-6:
                        continue
                    px_rec = prices_dec31.get(sym)
                    if px_rec is None:
                        continue
                    eff_px_dec31 = scale_quote_for_register_splits(
                        dec31_split_ctx,
                        aid,
                        sym,
                        px_rec[0],
                        px_rec[1],
                        prior_dec31,
                        from_market_prices=px_rec[2],
                    )
                    inv_dec31 += sh * eff_px_dec31
                acct_prior_bal = max(0.0, cash_dec31 + inv_dec31)
            else:
                has_opening_anchor = (not is_closed_acct) and any(
                    str(r["posted_date"])[:10] <= today_iso
                    and (
                        (
                            str(r["tx_type"] or "").strip().lower() == TX_TYPE_OPENING_CASH
                            and float(r["amount"] or 0.0) > 1e-9
                        )
                        or (
                            str(r["tx_type"] or "").strip().lower() == TX_TYPE_SHARES_IN
                            and int(r["id"]) not in rollover_shares_in_ids
                            and str(r["category"] or "").strip().lower() == "opening"
                            and float(r["shares_delta"] or 0.0) > 1e-9
                        )
                        or int(r["id"]) in rollover_from_day0_ids
                    )
                    for r in rows_a
                )
                if not has_opening_anchor:
                    acct_prior_bal = 0.0
                else:
                    ytd_rmd_conv_out = 0.0
                    ytd_new_inflows = 0.0
                    for r in rows_a:
                        if str(r["posted_date"])[:10] > today_iso:
                            continue
                        r_id_cur = int(r["id"])
                        dist_sum = evaluate_retirement_distribution_row(
                            r,
                            trad_splits_by_tx.get(r_id_cur, []),
                            account_type=acct_type_s,
                            is_inherited=is_inh,
                            is_employer_plan=is_emp_acct,
                            owner_age=owner_age_acct,
                            share_unit_price_fn=_resolve_ytd_shares_in_unit_price,
                        )
                        ytd_rmd_conv_out += dist_sum.total_prior_bal_addback

                        if int(r["is_split"] or 0) == 1:
                            for sp in trad_splits_by_tx.get(r_id_cur, []):
                                sp_amt = float(sp["amount"] or 0.0)
                                if sp_amt <= 0.0:
                                    continue
                                sp_cat = str(sp["category"] or "").strip().lower()
                                sp_src_aid = sp.get("transfer_account_id")
                                if sp_src_aid is not None and int(sp_src_aid) in acct_meta_by_id:
                                    s_m = acct_meta_by_id[int(sp_src_aid)]
                                    if (
                                        s_m["owner"] == owner
                                        and s_m["is_inherited"] == is_inh
                                        and s_m["account_type"] == acct_type_s
                                        and not has_prior_rows_by_aid[int(sp_src_aid)]
                                        and has_day0_anchor_any_state_by_aid[int(sp_src_aid)]
                                    ):
                                        continue
                                if sp_src_aid is not None or sp_cat in (
                                    "transfer",
                                    "contribution",
                                    "nondeductible_ira_contribution",
                                    "employer_match",
                                    "other_inflow",
                                ):
                                    ytd_new_inflows += sp_amt
                        else:
                            if r_id_cur in rollover_from_day0_ids:
                                continue
                            r_type = str(r["tx_type"] or "").strip().lower()
                            r_amt = float(r["amount"] or 0.0)
                            r_cat = str(r["category"] or "").strip().lower()
                            r_sh = float(r["shares_delta"] or 0.0)
                            if (
                                r_type == TX_TYPE_SHARES_IN
                                and r_sh > 1e-9
                                and (
                                    r_id_cur in rollover_shares_in_ids
                                    or r_cat != "opening"
                                )
                            ):
                                ytd_new_inflows += r_sh * _resolve_ytd_shares_in_unit_price(r)
                            elif (
                                r_amt > 0.0
                                and r_type != TX_TYPE_OPENING_CASH
                                and (
                                    r_type == TX_TYPE_TRANSFER
                                    or r_cat
                                    in (
                                        "transfer",
                                        "contribution",
                                        "nondeductible_ira_contribution",
                                        "employer_match",
                                        "other_inflow",
                                    )
                                )
                            ):
                                ytd_new_inflows += r_amt
                    acct_prior_bal = max(
                        0.0, float(acct["total_balance"]) + ytd_rmd_conv_out - ytd_new_inflows
                    )

            if is_inh:
                beneficiary_accounts.append(
                    {
                        "_is_closed_acct": is_closed_acct,
                        "account_id": aid,
                        "name": str(acct["name"]),
                        "owner": owner,
                        "tax_type": str(acct["account_type"]),
                        "balance": round(max(0.0, float(acct["total_balance"])), 2),
                        "prior_year_end_bal": round(acct_prior_bal, 2),
                        "inherited_rule": str(acct.get("inherited_rule") or ""),
                        "inherited_final_year": acct.get("inherited_final_year"),
                        "inherited_death_year": acct.get("inherited_death_year"),
                        "inherited_recalc_spouse": bool(acct.get("inherited_recalc_spouse", False)),
                        "inherited_initial_divisor": acct.get("inherited_initial_divisor"),
                    }
                )
            elif acct_type_s == ACCOUNT_TYPE_TRADITIONAL:
                is_open_emp_acct = (
                    not is_closed_acct and bool(acct.get("is_employer_plan", False))
                )
                if owner == ACCOUNT_OWNER_PERSON_2:
                    prior_p2_trad += acct_prior_bal
                    if is_open_emp_acct:
                        prior_p2_employer_plan_bal += acct_prior_bal
                else:
                    prior_p1_trad += acct_prior_bal
                    if is_open_emp_acct:
                        prior_p1_employer_plan_bal += acct_prior_bal

    prior_trad_total = prior_p1_trad + prior_p2_trad

    # Aggregate Year-0 YTD personal & beneficiary RMDs, QCDs, Roth conversions, and Rule 72(t) SEPP draws (`DRY-15`, `MF-02`)
    cur_year_ytd = int(today_iso[:4])
    ytd_start_iso = f"{cur_year_ytd}-01-01"
    p1_by_opt = int(profile["birth_year"]) if profile.get("birth_year") is not None else None
    p2_by_opt = (
        int(profile["spouse_birth_year"])
        if (has_partner and profile.get("spouse_birth_year") is not None)
        else None
    )
    p1_age_ytd = (cur_year_ytd - p1_by_opt) if p1_by_opt is not None else p1_age
    p2_age_ytd = (
        ((cur_year_ytd - p2_by_opt) if p2_by_opt is not None else p2_age)
        if has_partner
        else p1_age_ytd
    )
    with get_db_connection(db_path=db_path, write=False) as conn:
        ytd_ret_summary = compute_ytd_retirement_distributions_in_conn(
            conn,
            ytd_start_iso=ytd_start_iso,
            as_of_iso=today_iso,
            has_partner=has_partner,
            p1_age=p1_age_ytd,
            p2_age=p2_age_ytd,
            p1_birth_year=p1_by_opt,
            p2_birth_year=p2_by_opt,
        )

    ben_rmd_by_aid_map = ytd_ret_summary["ben_rmd_by_aid"]
    ben_raw_qcd_by_aid_map = ytd_ret_summary["ben_raw_qcd_by_aid"]
    ben_elig_qcd_by_aid_map = ytd_ret_summary["ben_elig_qcd_by_aid"]
    filtered_ben_accounts: List[Dict[str, Any]] = []
    for ben_item in beneficiary_accounts:
        b_aid = int(ben_item["account_id"])
        is_cl_ben = bool(ben_item.pop("_is_closed_acct", False))
        raw_ben_rmd = float(ben_rmd_by_aid_map.get(b_aid, 0.0))
        raw_ben_qcd = float(ben_raw_qcd_by_aid_map.get(b_aid, 0.0))
        if (
            is_cl_ben
            and float(ben_item["prior_year_end_bal"]) <= 1e-2
            and raw_ben_rmd <= 1e-2
            and raw_ben_qcd <= 1e-2
            and float(ben_item["balance"]) <= 1e-2
        ):
            continue
        ben_item["ytd_rmd_withdrawn"] = round(raw_ben_rmd, 2)
        ben_item["ytd_qcd_distributed"] = round(raw_ben_qcd, 2)
        ben_item["eligible_ytd_qcd_distributed"] = round(
            float(ben_elig_qcd_by_aid_map.get(b_aid, 0.0)), 2
        )
        filtered_ben_accounts.append(ben_item)
    beneficiary_accounts = sorted(
        filtered_ben_accounts,
        key=lambda b: (
            0 if b["inherited_final_year"] is not None else 1,
            int(b["inherited_final_year"]) if b["inherited_final_year"] is not None else 9999,
            int(b["account_id"]),
        ),
    )

    sum_pos_day_change = 0.0
    sum_pos_unrealized = 0.0
    sum_pos_cost_basis = 0.0
    sum_pos_prev_mkt = 0.0
    eligible_hh_pos_count = 0
    fresh_hh_pos_count = 0
    for p in active_positions:
        acct_t = str(p["account_type"])
        if acct_t == ACCOUNT_TYPE_OTHER_ASSET or acct_t in LIABILITY_ACCOUNT_TYPES:
            continue
        eligible_hh_pos_count += 1
        if p.get("day_change_dollars") is not None:
            fresh_hh_pos_count += 1
            sum_pos_day_change += float(p["day_change_dollars"])
        sum_pos_unrealized += float(p["unrealized_gain"])
        sum_pos_cost_basis += float(p["cost_basis_total"])
        sum_pos_prev_mkt += float(p["prev_close"]) * float(p["shares"])

    inv_cash_total = sum(
        max(0.0, float(a["cash_balance"]))
        for a in active_accounts
        if str(a["account_type"]) in INVESTMENT_ACCOUNT_TYPES
    )
    prev_inv_value = sum_pos_prev_mkt + inv_cash_total
    if eligible_hh_pos_count > 0 and fresh_hh_pos_count == 0:
        today_change_dollars: Optional[float] = None
        today_change_pct: Optional[float] = None
    else:
        today_change_dollars = round(sum_pos_day_change, 2)
        today_change_pct = (
            round((sum_pos_day_change / prev_inv_value) * 100.0, 2)
            if prev_inv_value > 1e-9
            else 0.0
        )
    total_unrealized_gain = round(sum_pos_unrealized, 2)
    total_unrealized_gain_pct = (
        round((sum_pos_unrealized / sum_pos_cost_basis) * 100.0, 2)
        if sum_pos_cost_basis > 1e-9
        else 0.0
    )

    with get_db_connection(db_path=db_path, write=False) as conn:
        portfolio_rows = conn.execute(
            "SELECT id, name, is_primary, sort_order FROM portfolios ORDER BY is_primary DESC, sort_order ASC, name ASC, id ASC"
        ).fetchall()

    by_portfolio: Dict[str, Dict[str, Any]] = {}
    for prow in portfolio_rows:
        pid = str(prow["id"])
        p_accts = [
            a
            for a in active_accounts
            if str(a["account_type"]) in INVESTMENT_ACCOUNT_TYPES
            and (str(a.get("portfolio_id") or "").strip() or PRIMARY_PORTFOLIO_ID) == pid
        ]
        p_acct_ids = {int(a["id"]) for a in p_accts}
        p_positions = [p for p in active_positions if int(p["account_id"]) in p_acct_ids]

        p_trad = 0.0
        p_roth = 0.0
        p_hsa = 0.0
        p_taxable = 0.0
        p_uninvested_cash = 0.0
        p_invested_val = 0.0
        p_day_chg = 0.0
        p_unrealized = 0.0
        p_cost_basis = 0.0
        p_prev_mkt = 0.0
        p_class_totals = {ASSET_CLASS_STOCK: 0.0, ASSET_CLASS_BOND: 0.0, ASSET_CLASS_CASH: 0.0}
        p_ticker_totals: Dict[str, float] = {}
        p_ticker_cls: Dict[str, str] = {}
        p_ticker_bucket_raw: Dict[str, Dict[str, float]] = {}

        p_fresh_pos_count = 0
        for p in p_positions:
            mkt_val = float(p["market_value"])
            if p.get("day_change_dollars") is not None:
                p_fresh_pos_count += 1
                p_day_chg += float(p["day_change_dollars"])
            p_unrealized += float(p["unrealized_gain"])
            p_cost_basis += float(p["cost_basis_total"])
            p_prev_mkt += float(p["prev_close"]) * float(p["shares"])
            if mkt_val <= 0.0:
                continue
            p_invested_val += mkt_val
            at = str(p["account_type"])
            sym = str(p["ticker"]).upper()
            acls = str(p["asset_class"])
            basis = float(p["cost_basis_total"])
            p_class_totals[acls] = p_class_totals.get(acls, 0.0) + mkt_val
            p_ticker_totals[sym] = p_ticker_totals.get(sym, 0.0) + mkt_val
            p_ticker_cls[sym] = acls
            if at in INVESTMENT_ACCOUNT_TYPES:
                b_entry = p_ticker_bucket_raw.setdefault(
                    sym,
                    {
                        ACCOUNT_TYPE_TAXABLE: 0.0,
                        ACCOUNT_TYPE_TRADITIONAL: 0.0,
                        ACCOUNT_TYPE_ROTH: 0.0,
                        ACCOUNT_TYPE_HSA: 0.0,
                    },
                )
                b_entry[at] += mkt_val
            if at == ACCOUNT_TYPE_TRADITIONAL:
                p_trad += mkt_val
            elif at == ACCOUNT_TYPE_ROTH:
                p_roth += mkt_val
            elif at == ACCOUNT_TYPE_HSA:
                p_hsa += mkt_val
                p_roth += mkt_val
            elif at == ACCOUNT_TYPE_TAXABLE:
                p_taxable += mkt_val

        for a in p_accts:
            acash = float(a["cash_balance"])
            if acash <= 0.0:
                continue
            p_uninvested_cash += acash
            p_class_totals[ASSET_CLASS_CASH] += acash
            p_ticker_totals["CASH"] = p_ticker_totals.get("CASH", 0.0) + acash
            at = str(a["account_type"])
            if at in INVESTMENT_ACCOUNT_TYPES:
                cash_b_entry = p_ticker_bucket_raw.setdefault(
                    "CASH",
                    {
                        ACCOUNT_TYPE_TAXABLE: 0.0,
                        ACCOUNT_TYPE_TRADITIONAL: 0.0,
                        ACCOUNT_TYPE_ROTH: 0.0,
                        ACCOUNT_TYPE_HSA: 0.0,
                    },
                )
                cash_b_entry[at] += acash
            if at == ACCOUNT_TYPE_TRADITIONAL:
                p_trad += acash
            elif at == ACCOUNT_TYPE_ROTH:
                p_roth += acash
            elif at == ACCOUNT_TYPE_HSA:
                p_hsa += acash
                p_roth += acash
            elif at == ACCOUNT_TYPE_TAXABLE:
                p_taxable += acash

        p_liquid_bal = p_trad + p_roth + p_taxable
        p_prev_inv = p_prev_mkt + p_uninvested_cash
        p_invested_weights = _compute_proxy_invested_weights(
            p_ticker_totals, p_ticker_cls, backtestable_tickers
        )
        p_ticker_dollars = {t: round(v, 2) for t, v in sorted(p_ticker_totals.items()) if v > 0.0}
        p_ticker_dollars_by_bucket: Dict[str, Dict[str, float]] = {}
        for t_sym, tot_rounded in p_ticker_dollars.items():
            raw_b_map = p_ticker_bucket_raw.get(t_sym) or {}
            rounded_b_map = {
                bk: round(max(0.0, float(raw_b_map.get(bk, 0.0))), 2)
                for bk in (
                    ACCOUNT_TYPE_TAXABLE,
                    ACCOUNT_TYPE_TRADITIONAL,
                    ACCOUNT_TYPE_ROTH,
                    ACCOUNT_TYPE_HSA,
                )
            }
            sum_b = round(sum(rounded_b_map.values()), 2)
            residual_b = round(tot_rounded - sum_b, 2)
            if abs(residual_b) > 0.0 and sum_b > 0.0:
                largest_bk = max(rounded_b_map.keys(), key=lambda bk_k: rounded_b_map[bk_k])
                rounded_b_map[largest_bk] = round(max(0.0, rounded_b_map[largest_bk] + residual_b), 2)
            p_ticker_dollars_by_bucket[t_sym] = rounded_b_map
        p_actual_reg_weights = (
            {t: round((v / p_liquid_bal) * 100.0, 2) for t, v in p_ticker_dollars.items()}
            if p_liquid_bal > 0.0
            else {}
        )
        p_roth_rounded = round(p_roth, 2)
        p_hsa_rounded = round(p_hsa, 2)
        p_roth_only_rounded = round(max(0.0, p_roth_rounded - p_hsa_rounded), 2)

        if len(p_positions) > 0 and p_fresh_pos_count == 0:
            p_today_chg_dollars: Optional[float] = None
            p_today_chg_pct: Optional[float] = None
        else:
            p_today_chg_dollars = round(p_day_chg, 2)
            p_today_chg_pct = round((p_day_chg / p_prev_inv) * 100.0, 2) if p_prev_inv > 1e-9 else 0.0

        by_portfolio[pid] = {
            "id": pid,
            "name": str(prow["name"]),
            "is_primary": bool(prow["is_primary"]),
            "sort_order": int(prow["sort_order"]),
            "account_ids": [int(a["id"]) for a in p_accts],
            DecumulationKeys.TRAD_BAL: round(p_trad, 2),
            DecumulationKeys.ROTH_BAL: p_roth_rounded,
            "roth_only_bal": p_roth_only_rounded,
            DecumulationKeys.HSA_BAL: p_hsa_rounded,
            DecumulationKeys.TAXABLE_BAL: round(p_taxable, 2),
            DecumulationKeys.CASH_BAL: round(p_uninvested_cash, 2),
            "invested_value": round(p_invested_val, 2),
            "liquid_balance": round(p_liquid_bal, 2),
            "total_cost_basis": round(p_cost_basis, 2),
            "today_change_dollars": p_today_chg_dollars,
            "today_change_pct": p_today_chg_pct,
            "total_unrealized_gain": round(p_unrealized, 2),
            "total_unrealized_gain_pct": round((p_unrealized / p_cost_basis) * 100.0, 2) if p_cost_basis > 1e-9 else 0.0,
            DecumulationKeys.OVERALL_ALLOCATION: _pct_split(p_class_totals),
            "positions": p_positions,
            "backtestable_tickers": sorted(
                {
                    str(pos["ticker"]).strip().upper()
                    for pos in p_positions
                    if str(pos["ticker"]).strip().upper() in backtestable_tickers
                }
            ),
            "ticker_dollars": p_ticker_dollars,
            "ticker_dollars_by_bucket": p_ticker_dollars_by_bucket,
            "actual_register_weights": p_actual_reg_weights,
            "invested_weights": p_invested_weights,
        }

    open_acct_ids = {int(a["id"]) for a in active_accounts}
    deduped_upcoming_transfers: Dict[Tuple[str, int], float] = {}
    upcoming_non_transfer_count = 0
    upcoming_non_transfer_net = 0.0
    upcoming_entry_count = 0

    for up_r in ledger.get("upcoming_tx_rows") or []:
        if int(up_r["account_id"]) not in open_acct_ids:
            continue
        upcoming_entry_count += 1
        up_id = int(up_r["id"])
        up_amt = float(up_r["amount"] or 0.0)
        up_tx_t = str(up_r["tx_type"] or "").strip().lower()
        up_cat = str(up_r["category"] or "").strip().lower()
        is_xfer_row = not bool(up_r["is_split"]) and (
            up_tx_t == TX_TYPE_TRANSFER
            or up_r["transfer_account_id"] is not None
            or up_r["transfer_tx_id"] is not None
            or up_cat == "transfer"
        )
        if is_xfer_row:
            pair_id = up_r["transfer_tx_id"]
            dedup_key = (
                ("pair", min(up_id, int(pair_id)))
                if pair_id is not None
                else ("single", up_id)
            )
            if dedup_key not in deduped_upcoming_transfers:
                deduped_upcoming_transfers[dedup_key] = abs(up_amt)
        else:
            upcoming_non_transfer_count += 1
            upcoming_non_transfer_net += up_amt

    after_trad = 0.0
    after_roth = 0.0
    after_hsa = 0.0
    after_taxable = 0.0
    after_cash = 0.0
    after_other = 0.0
    after_liability = 0.0
    affected_accounts: List[Dict[str, Any]] = []

    for acct in active_accounts:
        at = str(acct["account_type"])
        end_inv = float(acct["ending_invested_value"])
        end_cash = float(acct["ending_cash_balance"])
        (
            d_tr,
            d_ro,
            d_hs,
            d_tx,
            d_ca,
            d_ot,
            d_li,
        ) = _accumulate_account_balance_into_buckets(at, end_inv, end_cash)
        after_trad += d_tr
        after_roth += d_ro
        after_hsa += d_hs
        after_taxable += d_tx
        after_cash += d_ca
        after_other += d_ot
        after_liability += d_li

        up_cnt_a = int(acct.get("upcoming_transaction_count") or 0)
        if up_cnt_a > 0:
            affected_accounts.append(
                {
                    "account_id": int(acct["id"]),
                    "name": str(acct["name"]),
                    "account_type": at,
                    "today_balance": float(acct["total_balance"]),
                    "after_upcoming_balance": float(acct["ending_total_balance"]),
                    "upcoming_delta": round(
                        float(acct["ending_total_balance"]) - float(acct["total_balance"]),
                        2,
                    ),
                    "upcoming_count": up_cnt_a,
                    "next_upcoming_date": acct.get("next_upcoming_date"),
                }
            )

    after_liquid = after_trad + after_roth + after_taxable + after_cash
    after_total = after_liquid + after_other + after_liability
    after_roth_rounded = round(after_roth, 2)
    after_hsa_rounded = round(after_hsa, 2)
    after_roth_only_rounded = round(max(0.0, after_roth_rounded - after_hsa_rounded), 2)

    upcoming_summary = {
        "as_of_date": today_iso,
        "upcoming_entry_count": upcoming_entry_count,
        "upcoming_transfer_count": len(deduped_upcoming_transfers),
        "upcoming_transfer_amount": round(sum(deduped_upcoming_transfers.values()), 2),
        "upcoming_non_transfer_count": upcoming_non_transfer_count,
        "upcoming_non_transfer_net": round(upcoming_non_transfer_net, 2),
        "after_upcoming_trad_bal": round(after_trad, 2),
        "after_upcoming_roth_bal": after_roth_rounded,
        "after_upcoming_roth_only_bal": after_roth_only_rounded,
        "after_upcoming_hsa_bal": after_hsa_rounded,
        "after_upcoming_taxable_bal": round(after_taxable, 2),
        "after_upcoming_cash_bal": round(after_cash, 2),
        "after_upcoming_other_asset_bal": round(after_other, 2),
        "after_upcoming_liability_bal": round(after_liability, 2),
        "after_upcoming_liquid_net_worth": round(after_liquid, 2),
        "after_upcoming_total_net_worth": round(after_total, 2),
        "affected_accounts": affected_accounts,
    }

    roth_bal_rounded = round(roth_bal, 2)
    hsa_bal_rounded = round(hsa_bal, 2)
    roth_only_bal_rounded = round(max(0.0, roth_bal_rounded - hsa_bal_rounded), 2)
    personal_roth_only_bal = round(max(0.0, roth_only_bal_rounded - round(beneficiary_roth_bal, 2)), 2)
    if personal_roth_only_bal > 0.0:
        with get_db_connection(db_path=db_path, write=False) as conn:
            roth_contrib_basis_out, init_unseasoned_convs_out = (
                _reconstruct_personal_roth_basis_and_conversions(
                    conn, all_accounts, today_iso, personal_roth_only_bal
                )
            )
    else:
        roth_contrib_basis_out = 0.0
        init_unseasoned_convs_out = []

    return {
        "as_of_date": today_iso,
        DecumulationKeys.TRAD_BAL: round(trad_bal, 2),
        DecumulationKeys.PERSON_1_TRAD_BAL: round(person_1_trad_bal, 2),
        DecumulationKeys.PERSON_2_TRAD_BAL: round(person_2_trad_bal, 2),
        DecumulationKeys.PRIOR_YEAR_END_TRAD_BAL: round(prior_trad_total, 2),
        DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL: round(prior_p1_trad, 2),
        DecumulationKeys.PRIOR_YEAR_END_PERSON_2_TRAD_BAL: round(prior_p2_trad, 2),
        DecumulationKeys.PERSON_1_RMD_WITHDRAWN_YTD: ytd_ret_summary[
            DecumulationKeys.PERSON_1_RMD_WITHDRAWN_YTD
        ],
        DecumulationKeys.PERSON_2_RMD_WITHDRAWN_YTD: ytd_ret_summary[
            DecumulationKeys.PERSON_2_RMD_WITHDRAWN_YTD
        ],
        "person_1_emp_rmd_withdrawn_ytd": ytd_ret_summary["person_1_emp_rmd_withdrawn_ytd"],
        "person_2_emp_rmd_withdrawn_ytd": ytd_ret_summary["person_2_emp_rmd_withdrawn_ytd"],
        DecumulationKeys.BENEFICIARY_RMD_WITHDRAWN_YTD: ytd_ret_summary[
            DecumulationKeys.BENEFICIARY_RMD_WITHDRAWN_YTD
        ],
        DecumulationKeys.RMD_WITHDRAWN_YTD: ytd_ret_summary[DecumulationKeys.RMD_WITHDRAWN_YTD],
        DecumulationKeys.PERSON_1_QCD_YTD: ytd_ret_summary[DecumulationKeys.PERSON_1_QCD_YTD],
        DecumulationKeys.PERSON_2_QCD_YTD: ytd_ret_summary[DecumulationKeys.PERSON_2_QCD_YTD],
        DecumulationKeys.BENEFICIARY_QCD_YTD: ytd_ret_summary[
            DecumulationKeys.BENEFICIARY_QCD_YTD
        ],
        DecumulationKeys.QCD_YTD: ytd_ret_summary[DecumulationKeys.QCD_YTD],
        "ineligible_employer_plan_qcd_ytd": ytd_ret_summary["ineligible_employer_plan_qcd_ytd"],
        "under_age_qcd_ytd": ytd_ret_summary["under_age_qcd_ytd"],
        "over_cap_qcd_ytd": ytd_ret_summary["over_cap_qcd_ytd"],
        "person_1_non_rmd_trad_withdrawn_ytd": ytd_ret_summary[
            "person_1_non_rmd_trad_withdrawn_ytd"
        ],
        "person_2_non_rmd_trad_withdrawn_ytd": ytd_ret_summary[
            "person_2_non_rmd_trad_withdrawn_ytd"
        ],
        DecumulationKeys.PERSON_1_ROTH_CONVERTED_YTD: ytd_ret_summary[
            DecumulationKeys.PERSON_1_ROTH_CONVERTED_YTD
        ],
        DecumulationKeys.PERSON_2_ROTH_CONVERTED_YTD: ytd_ret_summary[
            DecumulationKeys.PERSON_2_ROTH_CONVERTED_YTD
        ],
        DecumulationKeys.ROTH_CONVERTED_YTD: ytd_ret_summary[
            DecumulationKeys.ROTH_CONVERTED_YTD
        ],
        DecumulationKeys.PERSON_1_SEPP_WITHDRAWN_YTD: ytd_ret_summary[
            DecumulationKeys.PERSON_1_SEPP_WITHDRAWN_YTD
        ],
        DecumulationKeys.PERSON_2_SEPP_WITHDRAWN_YTD: ytd_ret_summary[
            DecumulationKeys.PERSON_2_SEPP_WITHDRAWN_YTD
        ],
        DecumulationKeys.SEPP_WITHDRAWN_YTD: ytd_ret_summary[
            DecumulationKeys.SEPP_WITHDRAWN_YTD
        ],
        "derived_p1_employer_plan_bal": round(derived_p1_employer_plan_bal, 2),
        "derived_p2_employer_plan_bal": round(derived_p2_employer_plan_bal, 2),
        "person_1_ira_qcd_eligible_bal": round(person_1_ira_qcd_eligible_bal, 2),
        "person_2_ira_qcd_eligible_bal": round(person_2_ira_qcd_eligible_bal, 2),
        "prior_year_end_p1_employer_plan_bal": round(prior_p1_employer_plan_bal, 2),
        "prior_year_end_p2_employer_plan_bal": round(prior_p2_employer_plan_bal, 2),
        "any_employer_plan_flagged": any_employer_plan_flagged,
        DecumulationKeys.YOUNGER_SPOUSE_TRAD_SHARE: younger_spouse_trad_share,
        DecumulationKeys.ROTH_BAL: roth_bal_rounded,
        "roth_only_bal": roth_only_bal_rounded,
        "roth_contribution_basis": roth_contrib_basis_out,
        "initial_unseasoned_conversions": init_unseasoned_convs_out,
        DecumulationKeys.BENEFICIARY_TRAD_BAL: round(beneficiary_trad_bal, 2),
        DecumulationKeys.BENEFICIARY_ROTH_BAL: round(beneficiary_roth_bal, 2),
        DecumulationKeys.BENEFICIARY_ACCOUNTS: beneficiary_accounts,
        DecumulationKeys.HSA_BAL: hsa_bal_rounded,
        DecumulationKeys.TAXABLE_BAL: round(taxable_bal, 2),
        DecumulationKeys.TAXABLE_BASIS_TOTAL: round(clamped_taxable_basis, 2),
        DecumulationKeys.TAXABLE_BASIS_PCT: round(taxable_basis_pct, 2),
        DecumulationKeys.CASH_BAL: round(cash_bal, 2),
        "other_asset_bal": round(other_asset_bal, 2),
        "liability_bal": round(liability_bal, 2),
        "liquid_net_worth": round(liquid_net_worth, 2),
        "total_net_worth": round(total_net_worth, 2),
        "today_change_dollars": today_change_dollars,
        "today_change_pct": today_change_pct,
        "total_unrealized_gain": total_unrealized_gain,
        "total_unrealized_gain_pct": total_unrealized_gain_pct,
        "closed_account_count": closed_account_count,
        DecumulationKeys.OVERALL_ALLOCATION: _pct_split(class_totals),
        DecumulationKeys.BUCKET_ALLOCATIONS: {k: _pct_split(v) for k, v in bucket_class_totals.items()},
        "positions": active_positions,
        "backtestable_tickers": sorted(backtestable_tickers),
        "ticker_dollars": ticker_dollars,
        "actual_register_weights": actual_register_weights,
        "invested_weights": invested_weights,
        "by_portfolio": by_portfolio,
        "upcoming_summary": upcoming_summary,
    }


def _compute_proxy_invested_weights(
    ticker_totals: Mapping[str, float],
    ticker_class_map: Mapping[str, str],
    backtestable_tickers: Set[str],
) -> Dict[str, float]:
    eff_totals: Dict[str, float] = {}
    for sym, val in ticker_totals.items():
        if sym == "CASH" or val <= 0.0:
            continue
        if sym in backtestable_tickers:
            target_sym = sym
        else:
            cls = ticker_class_map.get(sym, ASSET_CLASS_STOCK)
            target_sym = (
                "BND"
                if cls == ASSET_CLASS_BOND
                else ("BIL" if cls == ASSET_CLASS_CASH else "VTI")
            )
        eff_totals[target_sym] = eff_totals.get(target_sym, 0.0) + val
    non_cash_tot = sum(eff_totals.values())
    if non_cash_tot <= 0.0:
        return {}
    return {sym: round(val / non_cash_tot, 6) for sym, val in eff_totals.items() if val > 0.0}


def _accumulate_account_balance_into_buckets(
    acct_type: str,
    inv_val: float,
    cash_val: float,
) -> Tuple[float, float, float, float, float, float, float]:
    """Returns `(trad, roth, hsa, taxable, cash, other, liability_signed)` deltas for one account."""
    trad = 0.0
    roth = 0.0
    hsa = 0.0
    taxable = 0.0
    cash = 0.0
    other = 0.0
    liab = 0.0
    if inv_val > 0.0:
        if acct_type == ACCOUNT_TYPE_OTHER_ASSET or acct_type in LIABILITY_ACCOUNT_TYPES:
            other += inv_val
        elif acct_type == ACCOUNT_TYPE_TRADITIONAL:
            trad += inv_val
        elif acct_type == ACCOUNT_TYPE_HSA:
            hsa += inv_val
            roth += inv_val
        elif acct_type == ACCOUNT_TYPE_ROTH:
            roth += inv_val
        elif acct_type == ACCOUNT_TYPE_TAXABLE:
            taxable += inv_val
        elif acct_type in CASH_ACCOUNT_TYPES:
            cash += inv_val

    if acct_type == ACCOUNT_TYPE_OTHER_ASSET:
        other += cash_val
    elif cash_val < 0.0:
        liab += cash_val
    elif cash_val > 0.0:
        if acct_type == ACCOUNT_TYPE_TRADITIONAL:
            trad += cash_val
        elif acct_type == ACCOUNT_TYPE_HSA:
            hsa += cash_val
            roth += cash_val
        elif acct_type == ACCOUNT_TYPE_ROTH:
            roth += cash_val
        elif acct_type == ACCOUNT_TYPE_TAXABLE:
            taxable += cash_val
        elif acct_type in CASH_ACCOUNT_TYPES or acct_type in LIABILITY_ACCOUNT_TYPES:
            cash += cash_val
    return trad, roth, hsa, taxable, cash, other, liab


def compute_net_worth_history(
    db_path: Optional[Union[str, Path]] = None,
    *,
    buckets: Optional[Dict[str, Any]] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Reconstructs chronological household net worth and per-tax-bucket balances from active
    `transactions` (`reconcile_status != 'superseded'`) in 64-bit Python:
      - Includes `is_closed` rollover/bank accounts on dates `d <= account_last_tx_date` (excluding
        `is_closed` accounts after `account_last_tx_date` and on the final Today point so Today
        matches `compute_portfolio_buckets()` to `$0.01`).
      - Values share holdings on date `d` using the most recent on-or-before unadjusted `close_price`
        in `market_prices` (never dividend-back-adjusted `adj_close`).
      - Falls back to step-held empirical register trade `price_per_share` (or earliest trade/spot
        price when `shares_in` preceded a priced trade) when no `market_prices` row `<= d` exists,
        recording affected symbols in `fallback_priced_tickers`.
      - Precomputes `range_summaries` (`1y`, `3y`, `5y`, `10y`, `max`) in Python.
    """
    with get_db_connection(db_path=db_path, write=False) as conn:
        user_tz = get_active_user_timezone(conn=conn)
        today_iso = (
            str(buckets["as_of_date"])[:10]
            if (buckets is not None and buckets.get("as_of_date"))
            else user_today(user_tz, now_utc).isoformat()
        )
        acct_rows = conn.execute("SELECT * FROM accounts ORDER BY id ASC").fetchall()
        tx_rows = conn.execute(
            """
            SELECT id, account_id, posted_date, tx_type, amount, category, ticker,
                   shares_delta, price_per_share, fee, cost_basis_delta
            FROM transactions
            WHERE COALESCE(reconcile_status, 'active') != 'superseded'
              AND substr(posted_date, 1, 10) <= ?
            ORDER BY substr(posted_date, 1, 10) ASC, id ASC
            """,
            (today_iso,),
        ).fetchall()
        future_split_rows_nw = conn.execute(
            """
            SELECT id, account_id, posted_date, tx_type, amount, category, ticker,
                   shares_delta, price_per_share, fee, cost_basis_delta
            FROM transactions
            WHERE COALESCE(reconcile_status, 'active') != 'superseded'
              AND substr(posted_date, 1, 10) > ?
              AND EB_LOWER(TRIM(COALESCE(tx_type, ''))) = ?
            ORDER BY substr(posted_date, 1, 10) ASC, id ASC
            """,
            (today_iso, TX_TYPE_STOCK_SPLIT),
        ).fetchall()

    accounts_raw = [hydrate_account_row(r) for r in acct_rows]
    acct_by_id: Dict[int, Dict[str, Any]] = {int(a["id"]): a for a in accounts_raw}
    valid_tx_rows = [r for r in tx_rows if int(r["account_id"]) in acct_by_id]
    valid_future_splits = [r for r in future_split_rows_nw if int(r["account_id"]) in acct_by_id]

    if not valid_tx_rows:
        return {
            "dates": [],
            "total_net_worth": [],
            "liquid_net_worth": [],
            "trad_bal": [],
            "roth_bal": [],
            "roth_only_bal": [],
            "hsa_bal": [],
            "taxable_bal": [],
            "cash_bal": [],
            "other_asset_bal": [],
            "liability_bal": [],
            "has_liabilities": False,
            "fallback_priced_tickers": [],
            "range_summaries": {},
        }

    live_buckets = (
        buckets
        if buckets is not None
        else compute_portfolio_buckets(
            db_path=db_path,
            as_of_date=today_iso,
            now_utc=now_utc,
        )
    )

    acct_first_tx_date: Dict[int, str] = {}
    acct_last_tx_date: Dict[int, str] = {}
    all_hist_syms: Set[str] = set()
    tx_dates_set: Set[date] = set()
    trade_price_map_by_sym: Dict[str, Dict[str, float]] = {}
    earliest_trade_price_by_sym: Dict[str, float] = {}

    for r in valid_tx_rows:
        aid = int(r["account_id"])
        d_str = str(r["posted_date"])[:10]
        if len(d_str) != 10:
            continue
        dt_obj = date.fromisoformat(d_str)
        tx_dates_set.add(dt_obj)
        if aid not in acct_first_tx_date or d_str < acct_first_tx_date[aid]:
            acct_first_tx_date[aid] = d_str
        if aid not in acct_last_tx_date or d_str > acct_last_tx_date[aid]:
            acct_last_tx_date[aid] = d_str

        sym = str(r["ticker"] or "").strip().upper()
        if sym and sym != "CASH":
            all_hist_syms.add(sym)
            u_px = extract_register_trade_unit_price(r)
            if u_px is not None and u_px > 0.0:
                trade_price_map_by_sym.setdefault(sym, {})[d_str] = u_px
                if sym not in earliest_trade_price_by_sym:
                    earliest_trade_price_by_sym[sym] = u_px


    mp_dates: Dict[str, List[str]] = {}
    mp_closes: Dict[str, List[float]] = {}
    checked_backfill_syms: Set[str] = set()
    if all_hist_syms:
        sym_list = sorted(all_hist_syms)
        ph_syms = ",".join("?" for _ in sym_list)
        seed_offline_market_data_if_available(db_path=db_path, extra_tickers=sym_list)
        with get_db_connection(db_path=db_path, write=False) as conn:
            has_backfill_tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='market_ticker_backfill_status'"
            ).fetchone()
            if has_backfill_tbl is not None:
                status_rows = conn.execute(
                    f"""
                    SELECT UPPER(TRIM(ticker)) AS sym
                    FROM market_ticker_backfill_status
                    WHERE UPPER(TRIM(ticker)) IN ({ph_syms})
                      AND status IN ('backfilled', 'unavailable')
                    """,
                    sym_list,
                ).fetchall()
                checked_backfill_syms = {str(r["sym"]) for r in status_rows}
            eod_cov_after = query_eod_coverage_by_ticker(conn, sym_list)
            mp_rows = conn.execute(
                f"""
                SELECT ticker, price_date, close_price, COALESCE(source, 'eod') AS src
                FROM market_prices
                WHERE ticker IN ({ph_syms})
                ORDER BY ticker ASC, price_date ASC
                """,
                sym_list,
            ).fetchall()
        for mr in mp_rows:
            cl_p = float(mr["close_price"] or 0.0)
            if math.isfinite(cl_p) and cl_p > 0.0:
                t_sym = str(mr["ticker"]).strip().upper()
                dt_row = str(mr["price_date"])[:10]
                src_row = str(mr["src"] or "eod")
                eod_c, eod_lo, eod_hi = eod_cov_after.get(t_sym, (0, "", ""))
                if src_row != "eod" and eod_c > 0 and eod_lo <= dt_row <= eod_hi:
                    continue
                mp_dates.setdefault(t_sym, []).append(dt_row)
                mp_closes.setdefault(t_sym, []).append(cl_p)

    trade_dates_by_sym: Dict[str, List[str]] = {}
    trade_vals_by_sym: Dict[str, List[float]] = {}
    for sym, dt_px_map in trade_price_map_by_sym.items():
        s_dts = sorted(dt_px_map.keys())
        trade_dates_by_sym[sym] = s_dts
        trade_vals_by_sym[sym] = [dt_px_map[k] for k in s_dts]

    split_adjustments = build_post_date_split_adjustments(
        [*valid_tx_rows, *valid_future_splits], mp_dates, mp_closes
    )

    first_dt = date.fromisoformat(min(acct_first_tx_date.values()))
    max_tx_dt = date.fromisoformat(max(acct_last_tx_date.values()))
    end_dt = max(date.fromisoformat(today_iso), max_tx_dt)
    span_days = (end_dt - first_dt).days

    chosen_dates: Set[date] = {first_dt, end_dt}
    for d_iso in acct_first_tx_date.values():
        chosen_dates.add(date.fromisoformat(d_iso))
    for aid, d_iso in acct_last_tx_date.items():
        last_d = date.fromisoformat(d_iso)
        chosen_dates.add(last_d)
        if acct_by_id[aid].get("is_closed") and last_d < end_dt:
            chosen_dates.add(last_d + timedelta(days=1))

    # Intentional simplification (<1% impact): multi-year Net Worth History chart display samples
    # Fridays (`1Y..10Y`) and month-ends (`> 10Y`) while pinning Today, account open/close dates,
    # and range summaries to `$0.01`-exact register balances (`0.00%` impact on Today & range summaries).
    if span_days <= 1096:
        chosen_dates |= tx_dates_set
        cur = first_dt
        while cur <= end_dt:
            if cur.weekday() < 5:
                chosen_dates.add(cur)
            cur += timedelta(days=1)
    else:
        for tx_d in tx_dates_set:
            if (end_dt - tx_d).days <= 366:
                chosen_dates.add(tx_d)
        cur = first_dt
        while cur <= end_dt:
            days_back = (end_dt - cur).days
            if days_back <= 366:
                if cur.weekday() < 5:
                    chosen_dates.add(cur)
            elif days_back <= 3653:
                if cur.weekday() == 4:
                    chosen_dates.add(cur)
            else:
                if (cur + timedelta(days=1)).month != cur.month:
                    chosen_dates.add(cur)
            cur += timedelta(days=1)

    eval_dates = [d.isoformat() for d in sorted(chosen_dates)]
    n_points = len(eval_dates)

    cash_by_aid: Dict[int, float] = {aid: 0.0 for aid in acct_by_id}
    shares_by_aid: Dict[int, Dict[str, float]] = {aid: {} for aid in acct_by_id}
    fallback_at_point: List[Set[str]] = [set() for _ in range(n_points)]

    out_total: List[float] = []
    out_liquid: List[float] = []
    out_trad: List[float] = []
    out_roth: List[float] = []
    out_roth_only: List[float] = []
    out_hsa: List[float] = []
    out_taxable: List[float] = []
    out_cash: List[float] = []
    out_other: List[float] = []
    out_liab: List[float] = []

    tx_idx = 0
    n_tx = len(valid_tx_rows)

    for pt_idx, d_iso in enumerate(eval_dates):
        while tx_idx < n_tx and str(valid_tx_rows[tx_idx]["posted_date"])[:10] <= d_iso:
            tr = valid_tx_rows[tx_idx]
            aid = int(tr["account_id"])
            cash_by_aid[aid] += float(tr["amount"] or 0.0)
            sym = str(tr["ticker"] or "").strip().upper()
            if sym and sym != "CASH":
                sh_d = float(tr["shares_delta"] or 0.0)
                shares_by_aid[aid][sym] = shares_by_aid[aid].get(sym, 0.0) + sh_d
            tx_idx += 1

        is_final_point = pt_idx == (n_points - 1)
        if is_final_point:
            for aid, acct in acct_by_id.items():
                if acct.get("is_closed", False):
                    continue
                for sym, net_sh in shares_by_aid[aid].items():
                    if abs(net_sh) <= 1e-6:
                        continue
                    dts_mp_fin = mp_dates.get(sym)
                    if not dts_mp_fin:
                        fallback_at_point[pt_idx].add(sym)
            final_roth = round(float(live_buckets[DecumulationKeys.ROTH_BAL]), 2)
            final_hsa = round(float(live_buckets.get(DecumulationKeys.HSA_BAL, 0.0)), 2)
            final_roth_only = round(max(0.0, final_roth - final_hsa), 2)
            out_trad.append(round(float(live_buckets[DecumulationKeys.TRAD_BAL]), 2))
            out_roth.append(final_roth)
            out_roth_only.append(final_roth_only)
            out_hsa.append(final_hsa)
            out_taxable.append(round(float(live_buckets[DecumulationKeys.TAXABLE_BAL]), 2))
            out_cash.append(round(float(live_buckets[DecumulationKeys.CASH_BAL]), 2))
            out_other.append(round(float(live_buckets["other_asset_bal"]), 2))
            out_liab.append(round(abs(min(0.0, float(live_buckets["liability_bal"]))), 2))
            out_liquid.append(round(float(live_buckets["liquid_net_worth"]), 2))
            out_total.append(round(float(live_buckets["total_net_worth"]), 2))
            continue

        d_trad = 0.0
        d_roth = 0.0
        d_hsa = 0.0
        d_taxable = 0.0
        d_cash = 0.0
        d_other = 0.0
        d_liab_signed = 0.0

        for aid, acct in acct_by_id.items():
            if acct.get("is_closed", False):
                last_tx_iso = acct_last_tx_date.get(aid)
                if not last_tx_iso or d_iso > last_tx_iso:
                    continue

            acct_type = str(acct["account_type"])
            acct_inv_val = 0.0
            for sym, net_sh in shares_by_aid[aid].items():
                if abs(net_sh) <= 1e-6:
                    continue
                dts_mp = mp_dates.get(sym)
                t_dts = trade_dates_by_sym.get(sym)
                px: Optional[float] = None
                px_from_mp = False
                if dts_mp:
                    m_i = bisect_right(dts_mp, d_iso) - 1
                    if m_i >= 0:
                        px = mp_closes[sym][m_i]
                        px_from_mp = True
                if t_dts:
                    t_i = bisect_right(t_dts, d_iso) - 1
                    if t_i >= 0:
                        if px is None:
                            px = trade_vals_by_sym[sym][t_i]
                            px_from_mp = False
                            fallback_at_point[pt_idx].add(sym)
                        elif dts_mp and d_iso > dts_mp[-1] and t_dts[t_i] > dts_mp[-1]:
                            px = trade_vals_by_sym[sym][t_i]
                            px_from_mp = False
                if px is None:
                    if sym in earliest_trade_price_by_sym:
                        px = earliest_trade_price_by_sym[sym]
                        px_from_mp = False
                        fallback_at_point[pt_idx].add(sym)
                    elif dts_mp:
                        px = mp_closes[sym][0]
                        px_from_mp = True
                        fallback_at_point[pt_idx].add(sym)
                    else:
                        raise ValueError(f"Missing empirical EOD price for register ticker '{sym}'.")

                if px_from_mp:
                    px *= lookup_post_date_split_factor(split_adjustments, aid, sym, d_iso)

                mkt_val = round(net_sh * px, 2)
                if mkt_val > 0.0:
                    acct_inv_val += mkt_val

            acct_cash = round(cash_by_aid[aid], 2)
            (
                b_tr,
                b_ro,
                b_hs,
                b_tx,
                b_ca,
                b_ot,
                b_li,
            ) = _accumulate_account_balance_into_buckets(acct_type, acct_inv_val, acct_cash)
            d_trad += b_tr
            d_roth += b_ro
            d_hsa += b_hs
            d_taxable += b_tx
            d_cash += b_ca
            d_other += b_ot
            d_liab_signed += b_li

        d_liquid = d_trad + d_roth + d_taxable + d_cash
        d_total = d_liquid + d_other + d_liab_signed
        d_roth_rounded = round(d_roth, 2)
        d_hsa_rounded = round(d_hsa, 2)
        d_roth_only_rounded = round(max(0.0, d_roth_rounded - d_hsa_rounded), 2)
        out_trad.append(round(d_trad, 2))
        out_roth.append(d_roth_rounded)
        out_roth_only.append(d_roth_only_rounded)
        out_hsa.append(d_hsa_rounded)
        out_taxable.append(round(d_taxable, 2))
        out_cash.append(round(d_cash, 2))
        out_other.append(round(d_other, 2))
        out_liab.append(round(abs(min(0.0, d_liab_signed)), 2))
        out_liquid.append(round(d_liquid, 2))
        out_total.append(round(d_total, 2))

    range_summaries: Dict[str, Dict[str, Any]] = {}
    end_idx = n_points - 1
    end_nw = out_total[end_idx]
    end_liq = out_liquid[end_idx]

    for r_key, r_years in (("1y", 1), ("3y", 3), ("5y", 5), ("10y", 10), ("max", 0)):
        if r_years <= 0:
            s_idx = 0
        else:
            cutoff_dt = add_years_clamped(end_dt, -r_years)
            if cutoff_dt.year < 1900:
                cutoff_dt = add_years_clamped(end_dt, -(end_dt.year - 1900))
            cutoff_iso = cutoff_dt.isoformat()
            if cutoff_iso <= eval_dates[0]:
                s_idx = 0
            else:
                cand_i = bisect_left(eval_dates, cutoff_iso)
                s_idx = min(end_idx, max(0, cand_i))
        start_nw = out_total[s_idx]
        start_liq = out_liquid[s_idx]
        chg_dollars = round(end_nw - start_nw, 2)
        chg_pct = (
            round(((end_nw - start_nw) / abs(start_nw)) * 100.0, 2)
            if abs(start_nw) > 1e-9
            else None
        )
        liq_chg_dollars = round(end_liq - start_liq, 2)
        liq_chg_pct = (
            round(((end_liq - start_liq) / abs(start_liq)) * 100.0, 2)
            if abs(start_liq) > 1e-9
            else None
        )
        has_nonpos_tot = any(v <= 0.0 for v in out_total[s_idx:])
        win_fb_set: Set[str] = set()
        for p_i in range(s_idx, n_points):
            win_fb_set.update(fallback_at_point[p_i])
        win_fb_sorted = sorted(win_fb_set)
        win_downloadable = [
            sym
            for sym in win_fb_sorted
            if not is_synthetic_or_non_yahoo_symbol(sym) and sym not in checked_backfill_syms
        ]
        win_unavailable = [
            sym
            for sym in win_fb_sorted
            if is_synthetic_or_non_yahoo_symbol(sym) or sym in checked_backfill_syms
        ]
        range_summaries[r_key] = {
            "start_index": s_idx,
            "start_date": eval_dates[s_idx],
            "end_date": eval_dates[end_idx],
            "start_net_worth": start_nw,
            "end_net_worth": end_nw,
            "change_dollars": chg_dollars,
            "change_pct": chg_pct,
            "start_liquid_net_worth": start_liq,
            "end_liquid_net_worth": end_liq,
            "liquid_change_dollars": liq_chg_dollars,
            "liquid_change_pct": liq_chg_pct,
            "has_nonpositive_total": has_nonpos_tot,
            "fallback_priced_tickers": win_fb_sorted,
            "downloadable_fallback_tickers": win_downloadable,
            "unavailable_fallback_tickers": win_unavailable,
        }

    return {
        "dates": eval_dates,
        "total_net_worth": out_total,
        "liquid_net_worth": out_liquid,
        "trad_bal": out_trad,
        "roth_bal": out_roth,
        "roth_only_bal": out_roth_only,
        "hsa_bal": out_hsa,
        "taxable_bal": out_taxable,
        "cash_bal": out_cash,
        "other_asset_bal": out_other,
        "liability_bal": out_liab,
        "has_liabilities": any(v > 0.0 for v in out_liab),
        "fallback_priced_tickers": range_summaries["max"]["fallback_priced_tickers"],
        "range_summaries": range_summaries,
    }
