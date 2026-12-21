"""
Pure-Register Liability Amortization & Debt-Free Trajectory Engine for Ebenezer Money.

Derives multi-year debt payoff schedules strictly from open negative-balance register
accounts (`loan`, `credit_card`, and overdrawn cash accounts):
  - Scheduled `loan` accounts amortize monthly in nominal dollars using empirical
    trailing 12-month `Checking/Savings/Cash -> Loan` register transfers (plus any
    sibling loan-interest split legs), never fabricating synthetic payments when no
    transfers exist (`is_unscheduled = True`).
  - Revolving `credit_card` and negative-cash accounts compound monthly at `apr / 12`
    and receive available household cash-flow surplus in highest-APR-first order before
    surplus flows into taxable brokerage additions.
  - Emits both constant Today's-dollar (`(1 + inflation_rate)^(-y)`) and nominal-dollar
    annual schedules so real and nominal trajectory views remain cent-consistent.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ebenezer.config import (
    ACCOUNT_TYPE_CASH,
    ACCOUNT_TYPE_CHECKING,
    ACCOUNT_TYPE_CREDIT_CARD,
    ACCOUNT_TYPE_LOAN,
    ACCOUNT_TYPE_SAVINGS,
    DEFAULT_ITEMIZED_DEDUCTION_MODE,
    DecumulationKeys,
    FILING_STATUS_MARRIED_JOINT,
    FILING_STATUS_MARRIED_SEP,
    IRC_163H3_MORTGAGE_CAP_DEFAULT,
    IRC_163H3_MORTGAGE_CAP_MFS,
    ITEMIZED_DEDUCTION_MODE_CUSTOM_OVERRIDE,
)
from ebenezer.finance.tax_engine import ScheduleADeductionInputs, normalize_filing_status

VALID_LIABILITY_ACCOUNT_TYPES = frozenset(
    {
        ACCOUNT_TYPE_LOAN,
        ACCOUNT_TYPE_CREDIT_CARD,
        ACCOUNT_TYPE_CHECKING,
        ACCOUNT_TYPE_SAVINGS,
        ACCOUNT_TYPE_CASH,
    }
)


def _require_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{field_name} must be a finite real number; got {value!r}.")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be finite; got {value!r}.")
    return out


def _require_int(value: Any, field_name: str, *, min_value: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        if isinstance(value, numbers.Real) and float(value).is_integer() and not isinstance(value, bool):
            ival = int(value)
        else:
            raise ValueError(f"{field_name} must be an integer; got {value!r}.")
    else:
        ival = int(value)
    if min_value is not None and ival < min_value:
        raise ValueError(f"{field_name} must be >= {min_value}; got {ival}.")
    return ival


def normalize_account_apr_decimal(raw_apy_yield: Any, field_name: str = "apy_yield") -> float:
    """
    Normalizes `accounts.apy_yield` to a non-negative decimal annual rate (`0.22` for `22.0%` APR).
    Values in `(1.0, 100.0]` entered via percentage API inputs are converted via `/ 100.0`.
    """
    val = _require_finite_float(raw_apy_yield, field_name)
    if val < 0.0 or val > 100.0:
        raise ValueError(f"{field_name} must be between 0.0 and 100.0; got {val}.")
    if val > 1.0:
        return val / 100.0
    return val


@dataclass(frozen=True)
class LiabilityAccountSpec:
    """Immutable specification of an open negative-balance liability account from the register."""

    account_id: int
    name: str
    account_type: str
    balance: float
    apr: float = 0.0
    annual_payment_nominal: float = 0.0
    principal_transfer_12m: float = 0.0
    sibling_interest_12m: float = 0.0
    has_any_register_activity: bool = False
    candidate_payee_hint: str = ""
    candidate_annual_dollars: float = 0.0
    is_deductible_mortgage: bool = False

    def __post_init__(self) -> None:
        aid = _require_int(self.account_id, "account_id", min_value=0)
        object.__setattr__(self, "account_id", aid)

        clean_name = str(self.name or "").strip()
        if not clean_name:
            raise ValueError("LiabilityAccountSpec.name cannot be empty.")
        object.__setattr__(self, "name", clean_name)

        clean_type = str(self.account_type or "").strip().lower()
        if clean_type not in VALID_LIABILITY_ACCOUNT_TYPES:
            raise ValueError(
                f"Invalid LiabilityAccountSpec.account_type '{self.account_type}'. "
                f"Expected one of {sorted(VALID_LIABILITY_ACCOUNT_TYPES)}."
            )
        object.__setattr__(self, "account_type", clean_type)

        bal_raw = _require_finite_float(self.balance, "balance")
        bal_mag = round(abs(bal_raw), 2) if abs(bal_raw) >= 0.005 else 0.0
        object.__setattr__(self, "balance", bal_mag)

        apr_val = _require_finite_float(self.apr, "apr")
        if apr_val < 0.0 or apr_val > 2.0:
            raise ValueError(
                f"LiabilityAccountSpec.apr must be a decimal rate in [0.0, 2.0]; got {apr_val}."
            )
        object.__setattr__(self, "apr", apr_val)

        ann_pay = _require_finite_float(self.annual_payment_nominal, "annual_payment_nominal")
        if ann_pay < 0.0:
            raise ValueError(
                f"LiabilityAccountSpec.annual_payment_nominal cannot be negative; got {ann_pay}."
            )
        object.__setattr__(self, "annual_payment_nominal", round(ann_pay, 2))

        p_xfer = _require_finite_float(self.principal_transfer_12m, "principal_transfer_12m")
        if p_xfer < 0.0:
            raise ValueError("principal_transfer_12m cannot be negative.")
        object.__setattr__(self, "principal_transfer_12m", round(p_xfer, 2))

        sib_int = _require_finite_float(self.sibling_interest_12m, "sibling_interest_12m")
        if sib_int < 0.0:
            raise ValueError("sibling_interest_12m cannot be negative.")
        object.__setattr__(self, "sibling_interest_12m", round(sib_int, 2))

        cand_amt = _require_finite_float(self.candidate_annual_dollars, "candidate_annual_dollars")
        if cand_amt < 0.0:
            raise ValueError("candidate_annual_dollars cannot be negative.")
        object.__setattr__(self, "candidate_annual_dollars", round(cand_amt, 2))
        object.__setattr__(self, "has_any_register_activity", bool(self.has_any_register_activity))
        object.__setattr__(self, "candidate_payee_hint", str(self.candidate_payee_hint or "").strip())
        object.__setattr__(
            self,
            "is_deductible_mortgage",
            bool(self.is_deductible_mortgage) and clean_type == ACCOUNT_TYPE_LOAN,
        )

    @property
    def is_loan(self) -> bool:
        return self.account_type == ACCOUNT_TYPE_LOAN


@dataclass(frozen=True)
class LiabilityPayoffPlan:
    """Typed multi-year real and nominal liability amortization schedule and Debt-Free summary."""

    start_year: int
    horizon_years: int
    inflation_rate: float
    has_liabilities: bool
    has_unscheduled_debt: bool
    has_payment_below_interest: bool
    initial_total_liability: float
    initial_loan_liability: float
    initial_revolving_liability: float
    debt_free_years: Optional[float]
    debt_free_calendar_year: Optional[int]
    years: Tuple[int, ...]
    real_liability_bal_by_year: Tuple[float, ...]
    nominal_liability_bal_by_year: Tuple[float, ...]
    real_loan_outflow_by_year: Tuple[float, ...]
    nominal_loan_outflow_by_year: Tuple[float, ...]
    real_cc_paydown_by_year: Tuple[float, ...]
    nominal_cc_paydown_by_year: Tuple[float, ...]
    real_cc_retirement_settle_by_year: Tuple[float, ...]
    nominal_cc_retirement_settle_by_year: Tuple[float, ...]
    real_investable_savings_by_year: Tuple[float, ...]
    nominal_investable_savings_by_year: Tuple[float, ...]
    per_account_payoff: Tuple[Dict[str, Any], ...]
    accounting_prompts: Tuple[Dict[str, Any], ...]
    real_deductible_mortgage_interest_by_year: Tuple[float, ...] = ()
    nominal_deductible_mortgage_interest_by_year: Tuple[float, ...] = ()

    def _index_for_year(self, calendar_year: int) -> Optional[int]:
        offset = int(calendar_year) - self.start_year
        if 0 <= offset < self.horizon_years:
            return offset
        return None

    def real_liability_bal_for_year(self, calendar_year: int) -> float:
        """Returns signed (`<= 0.0`) ending liability balance in Today's real dollars for `calendar_year`."""
        idx = self._index_for_year(calendar_year)
        if idx is None:
            return self.real_liability_bal_by_year[-1] if self.real_liability_bal_by_year else 0.0
        return self.real_liability_bal_by_year[idx]

    def real_loan_outflow_for_year(self, calendar_year: int) -> float:
        """Returns scheduled contractual loan payment (`>= 0.0`) in Today's real dollars for `calendar_year`."""
        idx = self._index_for_year(calendar_year)
        if idx is None:
            return 0.0
        return self.real_loan_outflow_by_year[idx]

    def real_cc_paydown_for_year(self, calendar_year: int) -> float:
        """Returns working-year surplus revolving debt paydown (`>= 0.0`) in Today's real dollars."""
        idx = self._index_for_year(calendar_year)
        if idx is None:
            return 0.0
        return self.real_cc_paydown_by_year[idx]

    def real_cc_retirement_settle_for_year(self, calendar_year: int) -> float:
        """Returns retired-year revolving balance settlement (`>= 0.0`) in Today's real dollars."""
        idx = self._index_for_year(calendar_year)
        if idx is None:
            return 0.0
        return self.real_cc_retirement_settle_by_year[idx]

    def real_deductible_mortgage_interest_for_year(self, calendar_year: int) -> float:
        """Returns IRC §163(h)(3)-capped deductible mortgage interest in Today's real dollars."""
        idx = self._index_for_year(calendar_year)
        if idx is None or idx >= len(self.real_deductible_mortgage_interest_by_year):
            return 0.0
        return self.real_deductible_mortgage_interest_by_year[idx]

    def to_summary_dict(self) -> Dict[str, Any]:
        """Serializes UI summary telemetry for `Overview` and `Projections` Debt-Free pills and popovers."""
        return {
            "start_year": self.start_year,
            "horizon_years": self.horizon_years,
            "has_liabilities": self.has_liabilities,
            "liability_bal": round(-self.initial_total_liability, 2) if self.initial_total_liability > 0.0 else 0.0,
            "loan_bal": round(-self.initial_loan_liability, 2) if self.initial_loan_liability > 0.0 else 0.0,
            "revolving_bal": round(-self.initial_revolving_liability, 2) if self.initial_revolving_liability > 0.0 else 0.0,
            "has_unscheduled_debt": self.has_unscheduled_debt,
            "has_payment_below_interest": self.has_payment_below_interest,
            "initial_total_liability": round(self.initial_total_liability, 2),
            "initial_loan_liability": round(self.initial_loan_liability, 2),
            "initial_revolving_liability": round(self.initial_revolving_liability, 2),
            "debt_free_years": self.debt_free_years,
            "debt_free_calendar_year": self.debt_free_calendar_year,
            "years": list(self.years),
            "real_liability_bal_by_year": list(self.real_liability_bal_by_year),
            "nominal_liability_bal_by_year": list(self.nominal_liability_bal_by_year),
            "real_loan_outflow_by_year": list(self.real_loan_outflow_by_year),
            "nominal_loan_outflow_by_year": list(self.nominal_loan_outflow_by_year),
            "real_cc_paydown_by_year": list(self.real_cc_paydown_by_year),
            "nominal_cc_paydown_by_year": list(self.nominal_cc_paydown_by_year),
            "real_investable_savings_by_year": list(self.real_investable_savings_by_year),
            "real_deductible_mortgage_interest_by_year": list(
                self.real_deductible_mortgage_interest_by_year
            ),
            "nominal_deductible_mortgage_interest_by_year": list(
                self.nominal_deductible_mortgage_interest_by_year
            ),
            "per_account_payoff": [dict(item) for item in self.per_account_payoff],
            "accounting_prompts": [dict(item) for item in self.accounting_prompts],
        }


def extract_liability_specs_from_accounts(
    accounts: Sequence[Mapping[str, Any]],
    debt_service_12m: Optional[Mapping[str, Any]] = None,
) -> List[LiabilityAccountSpec]:
    """
    Builds `LiabilityAccountSpec` items from open accounts with negative settled cash balances
    (`cash_balance < -0.005`) and pure-register `debt_service_12m` transfer diagnostics.
    """
    ds = debt_service_12m or {}
    loan_xfers = ds.get("loan_transfers_by_account_id") or {}
    unlinked_list = ds.get("unlinked_loan_accounts") or []
    unlinked_by_id: Dict[int, Mapping[str, Any]] = {}
    for item in unlinked_list:
        if isinstance(item, Mapping) and item.get("account_id") is not None:
            unlinked_by_id[int(item["account_id"])] = item

    specs: List[LiabilityAccountSpec] = []
    for acct in accounts:
        if bool(acct.get("is_closed", False)):
            continue
        acct_type = str(acct.get("account_type") or "").strip().lower()
        if acct_type not in VALID_LIABILITY_ACCOUNT_TYPES:
            continue
        cash_bal = _require_finite_float(acct.get("cash_balance", 0.0), "account.cash_balance")
        if cash_bal >= -0.005:
            continue
        aid = _require_int(acct["id"], "account.id", min_value=0)
        apr_dec = normalize_account_apr_decimal(acct.get("apy_yield", 0.0), "account.apy_yield")

        xfer_info = loan_xfers.get(str(aid)) or loan_xfers.get(aid) or {}
        if isinstance(xfer_info, Mapping):
            p_xfer = max(0.0, float(xfer_info.get("principal_or_pi_transfer_12m", 0.0) or 0.0))
            sib_int = max(0.0, float(xfer_info.get("sibling_loan_interest_12m", 0.0) or 0.0))
            ann_pay = max(0.0, float(xfer_info.get("annual_payment", p_xfer + sib_int) or 0.0))
        else:
            p_xfer = 0.0
            sib_int = 0.0
            ann_pay = 0.0

        unl = unlinked_by_id.get(aid, {})
        has_act = bool(
            unl.get("has_any_register_activity", int(acct.get("transaction_count", 0) or 0) > 1)
        )
        cand_hint = str(unl.get("candidate_payee_hint") or "").strip()
        cand_dollars = max(0.0, float(unl.get("candidate_annual_dollars", 0.0) or 0.0))

        specs.append(
            LiabilityAccountSpec(
                account_id=aid,
                name=str(acct.get("name") or f"Account {aid}"),
                account_type=acct_type,
                balance=abs(cash_bal),
                apr=apr_dec,
                annual_payment_nominal=ann_pay if acct_type == ACCOUNT_TYPE_LOAN else 0.0,
                principal_transfer_12m=p_xfer if acct_type == ACCOUNT_TYPE_LOAN else 0.0,
                sibling_interest_12m=sib_int if acct_type == ACCOUNT_TYPE_LOAN else 0.0,
                has_any_register_activity=has_act,
                candidate_payee_hint=cand_hint,
                candidate_annual_dollars=cand_dollars,
                is_deductible_mortgage=(
                    acct_type == ACCOUNT_TYPE_LOAN and bool(acct.get("is_deductible_mortgage", False))
                ),
            )
        )
    return specs


def build_liability_payoff_plan(
    liabilities: Sequence[LiabilityAccountSpec],
    *,
    start_year: int,
    horizon_years: int,
    inflation_rate: float = 0.025,
    net_non_retirement_inflows: float = 0.0,
    external_retirement_contributions: float = 0.0,
    permanent_core_spend: float = 0.0,
    retirement_year_offset: Optional[int] = None,
    working_pre_debt_cash_by_year: Optional[Mapping[int, float]] = None,
    missing_loan_account_prompt: Optional[Mapping[str, Any]] = None,
    filing_status: str = FILING_STATUS_MARRIED_JOINT,
) -> LiabilityPayoffPlan:
    """
    Computes monthly-stepped nominal debt amortization deflated to constant Today's dollars:
      1. Scheduled `loan` accounts (`annual_payment_nominal > 0`) apply `min(bal + interest_m,
         P_nom / 12)` monthly until `$0.00`. If `P_nom / 12 <= interest_m`, flags
         `payment_below_interest = True` without infinite loops.
      2. Unlinked `loan` accounts (`annual_payment_nominal == 0`) set `is_unscheduled = True`,
         fabricate `$0` payments, carry nominal balance flat at `-B` (eroding by `(1 + π)^(-y)`
         in real dollars), and emit an actionable transfer-linking prompt.
      3. Revolving `credit_card` / negative-cash accounts compound monthly at `apr / 12` and
         absorb available working cash-flow surplus (after permanent core spend and active loan
         payments) in highest-APR-first order before surplus enters `real_investable_savings_by_year`.
         When already retired (`retirement_year_offset == 0`), revolving balances settle in the
         initial retirement year via `real_cc_retirement_settle_by_year`.
    """
    yr_0 = _require_int(start_year, "start_year", min_value=1900)
    horizon = _require_int(horizon_years, "horizon_years", min_value=1)
    inf_rate = _require_finite_float(inflation_rate, "inflation_rate")
    if inf_rate < 0.0 or inf_rate > 0.50:
        raise ValueError(f"inflation_rate must be in [0.0, 0.50]; got {inf_rate}.")

    non_ret_in = max(0.0, _require_finite_float(net_non_retirement_inflows, "net_non_retirement_inflows"))
    ext_ret_in = max(
        0.0,
        _require_finite_float(external_retirement_contributions, "external_retirement_contributions"),
    )
    perm_spend = max(0.0, _require_finite_float(permanent_core_spend, "permanent_core_spend"))

    eff_ret_offset: Optional[int] = None
    if retirement_year_offset is not None:
        eff_ret_offset = _require_int(retirement_year_offset, "retirement_year_offset", min_value=0)

    active_specs = [spec for spec in liabilities if spec.balance >= 0.005]
    loan_specs = sorted(
        [s for s in active_specs if s.is_loan],
        key=lambda s: (-s.apr, s.balance, s.account_id),
    )
    rev_specs = sorted(
        [s for s in active_specs if not s.is_loan],
        key=lambda s: (-s.apr, s.balance, s.account_id),
    )

    init_loan_tot = round(sum(s.balance for s in loan_specs), 2)
    init_rev_tot = round(sum(s.balance for s in rev_specs), 2)
    init_tot = round(init_loan_tot + init_rev_tot, 2)

    prompts: List[Dict[str, Any]] = []
    if missing_loan_account_prompt and isinstance(missing_loan_account_prompt, Mapping):
        prompts.append(dict(missing_loan_account_prompt))

    loan_bal: Dict[int, float] = {s.account_id: float(s.balance) for s in loan_specs}
    rev_bal: Dict[int, float] = {s.account_id: float(s.balance) for s in rev_specs}

    payoff_month_by_id: Dict[int, Optional[int]] = {s.account_id: None for s in active_specs}
    total_interest_nom_by_id: Dict[int, float] = {s.account_id: 0.0 for s in active_specs}
    total_paid_nom_by_id: Dict[int, float] = {s.account_id: 0.0 for s in active_specs}
    below_interest_ids: set[int] = set()
    unscheduled_ids: set[int] = set()
    retired_lump_sum_ids: set[int] = set()
    retirement_settle_month_by_id: Dict[int, int] = {}
    has_any_working_months = False
    rev_bal_before_ret_settle: Dict[int, float] = {}

    for s in loan_specs:
        if s.annual_payment_nominal <= 0.005:
            unscheduled_ids.add(s.account_id)
            hint_msg = (
                f"Found recurring '{s.candidate_payee_hint}' outflows (${s.candidate_annual_dollars:,.0f}/yr) — "
                f"record payments as Checking → {s.name} transfers so payoff can be projected."
                if s.candidate_payee_hint
                else f"No Checking → {s.name} transfers recorded in the last 12 months. "
                f"Record loan payments as transfers to project payoff."
            )
            prompts.append(
                {
                    "prompt_type": "unlinked_loan_account",
                    "account_id": s.account_id,
                    "account_name": s.name,
                    "balance_dollars": round(-s.balance, 2),
                    "apr_pct": round(s.apr * 100.0, 2),
                    "has_any_register_activity": s.has_any_register_activity,
                    "candidate_payee_hint": s.candidate_payee_hint,
                    "candidate_annual_dollars": s.candidate_annual_dollars,
                    "message": hint_msg,
                }
            )
        else:
            first_mo_int = s.balance * (s.apr / 12.0)
            if (s.annual_payment_nominal / 12.0) <= first_mo_int + 1e-9 and s.apr > 0.0:
                below_interest_ids.add(s.account_id)

    years_out: List[int] = []
    real_liab_end: List[float] = []
    nom_liab_end: List[float] = []
    real_loan_out: List[float] = []
    nom_loan_out: List[float] = []
    real_cc_pay: List[float] = []
    nom_cc_pay: List[float] = []
    real_cc_ret_settle: List[float] = []
    nom_cc_ret_settle: List[float] = []
    real_inv_sav: List[float] = []
    nom_inv_sav: List[float] = []
    real_ded_mort_int: List[float] = []
    nom_ded_mort_int: List[float] = []
    norm_fs = normalize_filing_status(filing_status or FILING_STATUS_MARRIED_JOINT)
    mortgage_principal_cap = (
        IRC_163H3_MORTGAGE_CAP_MFS
        if norm_fs == FILING_STATUS_MARRIED_SEP
        else IRC_163H3_MORTGAGE_CAP_DEFAULT
    )

    for y_idx in range(horizon):
        cal_year = yr_0 + y_idx
        years_out.append(cal_year)
        inf_factor = math.pow(1.0 + inf_rate, y_idx)
        is_working_yr = eff_ret_offset is None or y_idx < eff_ret_offset

        if is_working_yr:
            if working_pre_debt_cash_by_year is not None and cal_year in working_pre_debt_cash_by_year:
                real_pre_debt_yr = max(0.0, float(working_pre_debt_cash_by_year[cal_year]))
                real_ext_ret_yr = ext_ret_in
            else:
                real_pre_debt_yr = non_ret_in - perm_spend
                real_ext_ret_yr = ext_ret_in
            nom_pre_debt_mo = (real_pre_debt_yr * inf_factor) / 12.0
            nom_ext_ret_yr = real_ext_ret_yr * inf_factor
        else:
            nom_pre_debt_mo = 0.0
            nom_ext_ret_yr = 0.0

        yr_loan_paid_nom = 0.0
        yr_ded_mort_int_nom = 0.0
        yr_cc_paid_nom = 0.0
        yr_cc_ret_settle_nom = 0.0
        yr_non_ret_inv_surplus_nom = 0.0
        yr_unpaid_expense_shortfall_nom = 0.0

        for m_in_yr in range(12):
            global_month = y_idx * 12 + m_in_yr + 1
            mo_loan_paid_nom = 0.0
            active_ded_mort_principal = sum(
                loan_bal[s.account_id]
                for s in loan_specs
                if s.is_deductible_mortgage
                and loan_bal[s.account_id] > 1e-6
                and s.account_id not in unscheduled_ids
            )
            mort_proration = (
                min(1.0, mortgage_principal_cap / active_ded_mort_principal)
                if active_ded_mort_principal > mortgage_principal_cap
                else 1.0
            )

            # 1. Step scheduled & unscheduled loan accounts
            for s in loan_specs:
                aid = s.account_id
                cur_b = loan_bal[aid]
                if cur_b <= 1e-6:
                    loan_bal[aid] = 0.0
                    continue
                if aid in unscheduled_ids:
                    # Pure register rule: $0 fabricated payment; carry nominal balance flat
                    continue
                int_m = cur_b * (s.apr / 12.0)
                sched_m = s.annual_payment_nominal / 12.0
                if aid in below_interest_ids and sched_m <= int_m:
                    # Cap unamortized interest growth cleanly when payment <= monthly interest
                    total_interest_nom_by_id[aid] += sched_m
                    total_paid_nom_by_id[aid] += sched_m
                    mo_loan_paid_nom += sched_m
                    if s.is_deductible_mortgage:
                        yr_ded_mort_int_nom += sched_m * mort_proration
                    continue
                pay_m = min(cur_b + int_m, sched_m)
                nxt_b = max(0.0, cur_b + int_m - pay_m)
                loan_bal[aid] = 0.0 if nxt_b <= 1e-6 else nxt_b
                total_interest_nom_by_id[aid] += int_m
                total_paid_nom_by_id[aid] += pay_m
                mo_loan_paid_nom += pay_m
                if s.is_deductible_mortgage:
                    yr_ded_mort_int_nom += int_m * mort_proration
                if loan_bal[aid] == 0.0 and payoff_month_by_id[aid] is None:
                    payoff_month_by_id[aid] = global_month

            yr_loan_paid_nom += mo_loan_paid_nom

            # 2. Step revolving credit_card / negative-cash accounts
            if is_working_yr:
                has_any_working_months = True
                net_after_loans_mo = nom_pre_debt_mo - mo_loan_paid_nom
                if net_after_loans_mo < 0.0:
                    yr_unpaid_expense_shortfall_nom += abs(net_after_loans_mo)
                    avail_surplus_mo = 0.0
                else:
                    avail_surplus_mo = net_after_loans_mo

                # Accrue monthly interest on open revolving balances
                mo_int_by_rev: Dict[int, float] = {}
                mo_paid_by_rev: Dict[int, float] = {s.account_id: 0.0 for s in rev_specs}
                for s in rev_specs:
                    aid = s.account_id
                    cur_b = rev_bal[aid]
                    if cur_b <= 1e-6:
                        rev_bal[aid] = 0.0
                        mo_int_by_rev[aid] = 0.0
                        continue
                    # Intentional simplification (<1% impact): Revolving credit-card projections compound
                    # monthly at `apr ÷ 12` rather than daily average balance (`0.02%–0.15%/yr` diff).
                    int_c = cur_b * (s.apr / 12.0)
                    rev_bal[aid] = cur_b + int_c
                    total_interest_nom_by_id[aid] += int_c
                    mo_int_by_rev[aid] = int_c

                # Cover accrued monthly interest across cards first, then avalanche highest-APR principal
                for s in rev_specs:
                    aid = s.account_id
                    if rev_bal[aid] <= 1e-6 or avail_surplus_mo <= 1e-9:
                        continue
                    int_pay = min(rev_bal[aid], mo_int_by_rev.get(aid, 0.0), avail_surplus_mo)
                    if int_pay > 0.0:
                        rev_bal[aid] = max(0.0, rev_bal[aid] - int_pay)
                        avail_surplus_mo = max(0.0, avail_surplus_mo - int_pay)
                        total_paid_nom_by_id[aid] += int_pay
                        mo_paid_by_rev[aid] += int_pay
                        yr_cc_paid_nom += int_pay
                        if rev_bal[aid] <= 1e-6:
                            rev_bal[aid] = 0.0
                            if payoff_month_by_id[aid] is None:
                                payoff_month_by_id[aid] = global_month

                for s in rev_specs:
                    aid = s.account_id
                    if rev_bal[aid] <= 1e-6 or avail_surplus_mo <= 1e-9:
                        continue
                    prin_pay = min(rev_bal[aid], avail_surplus_mo)
                    rev_bal[aid] = max(0.0, rev_bal[aid] - prin_pay)
                    avail_surplus_mo = max(0.0, avail_surplus_mo - prin_pay)
                    total_paid_nom_by_id[aid] += prin_pay
                    mo_paid_by_rev[aid] += prin_pay
                    yr_cc_paid_nom += prin_pay
                    if rev_bal[aid] <= 1e-6:
                        rev_bal[aid] = 0.0
                        if payoff_month_by_id[aid] is None:
                            payoff_month_by_id[aid] = global_month

                if y_idx == 0 and m_in_yr == 0:
                    for s in rev_specs:
                        aid = s.account_id
                        if s.apr > 0.0 and mo_paid_by_rev[aid] < mo_int_by_rev.get(aid, 0.0) - 1e-9:
                            below_interest_ids.add(aid)

                yr_non_ret_inv_surplus_nom += avail_surplus_mo
            else:
                # Retired year: settle any remaining revolving balance in month 1 from portfolio withdrawals
                for s in rev_specs:
                    aid = s.account_id
                    cur_b = rev_bal[aid]
                    if cur_b <= 1e-6:
                        rev_bal[aid] = 0.0
                        continue
                    if aid not in rev_bal_before_ret_settle:
                        rev_bal_before_ret_settle[aid] = cur_b
                    # Intentional simplification (<1% impact): Revolving credit-card projections compound
                    # monthly at `apr ÷ 12` rather than daily average balance (`0.02%–0.15%/yr` diff).
                    int_c = cur_b * (s.apr / 12.0)
                    settle_amt = cur_b + int_c
                    rev_bal[aid] = 0.0
                    total_interest_nom_by_id[aid] += int_c
                    total_paid_nom_by_id[aid] += settle_amt
                    yr_cc_ret_settle_nom += settle_amt
                    retired_lump_sum_ids.add(aid)
                    if aid not in retirement_settle_month_by_id:
                        retirement_settle_month_by_id[aid] = global_month
                    if payoff_month_by_id[aid] is None:
                        payoff_month_by_id[aid] = global_month

        nom_end_tot = sum(loan_bal.values()) + sum(rev_bal.values())
        nom_end_signed = -round(nom_end_tot, 2) if nom_end_tot >= 0.005 else 0.0
        real_end_signed = -round(nom_end_tot / inf_factor, 2) if nom_end_tot >= 0.005 else 0.0

        nom_liab_end.append(nom_end_signed)
        real_liab_end.append(real_end_signed)

        nom_loan_out.append(round(yr_loan_paid_nom, 2))
        real_loan_out.append(round(yr_loan_paid_nom / inf_factor, 2))
        nom_ded_mort_int.append(round(yr_ded_mort_int_nom, 2))
        real_ded_mort_int.append(round(yr_ded_mort_int_nom / inf_factor, 2))

        nom_cc_pay.append(round(yr_cc_paid_nom, 2))
        real_cc_pay.append(round(yr_cc_paid_nom / inf_factor, 2))

        nom_cc_ret_settle.append(round(yr_cc_ret_settle_nom, 2))
        real_cc_ret_settle.append(round(yr_cc_ret_settle_nom / inf_factor, 2))

        if is_working_yr:
            tot_nom_inv = max(
                0.0,
                nom_ext_ret_yr + yr_non_ret_inv_surplus_nom - yr_unpaid_expense_shortfall_nom,
            )
        else:
            tot_nom_inv = 0.0
        nom_inv_sav.append(round(tot_nom_inv, 2))
        real_inv_sav.append(round(tot_nom_inv / inf_factor, 2))

    if has_any_working_months:
        for s in rev_specs:
            aid = s.account_id
            if s.apr <= 0.0:
                continue
            pre_settle_b = rev_bal_before_ret_settle.get(aid, rev_bal[aid])
            if (
                pre_settle_b <= 0.01
                and payoff_month_by_id.get(aid) is not None
                and aid not in retired_lump_sum_ids
            ):
                below_interest_ids.discard(aid)
            elif pre_settle_b >= s.balance - 0.005:
                below_interest_ids.add(aid)

    has_liab = len(active_specs) > 0
    has_unsched = len(unscheduled_ids) > 0
    has_below_int = len(below_interest_ids) > 0

    per_acct_out: List[Dict[str, Any]] = []
    all_paid = True
    max_payoff_month = 0
    for s in [*rev_specs, *loan_specs]:
        aid = s.account_id
        end_b = loan_bal[aid] if s.is_loan else rev_bal[aid]
        p_mo = payoff_month_by_id.get(aid)
        is_unsched = aid in unscheduled_ids
        is_below_int = aid in below_interest_ids
        settled_at_ret = aid in retired_lump_sum_ids
        ret_settle_mo = retirement_settle_month_by_id.get(aid)
        ret_settle_cal_yr = (
            (yr_0 + ((ret_settle_mo - 1) // 12)) if ret_settle_mo is not None else None
        )
        if is_unsched:
            payoff_source = "unscheduled"
        elif settled_at_ret:
            payoff_source = "retirement_lump_sum"
        elif end_b <= 0.01 and p_mo is not None:
            payoff_source = "cash_flow"
        else:
            payoff_source = "unpaid"

        if is_unsched or is_below_int or end_b > 0.01 or p_mo is None:
            all_paid = False
            eff_payoff_mo: Optional[int] = None
            payoff_yrs: Optional[float] = None
            payoff_cal_yr: Optional[int] = None
        else:
            eff_payoff_mo = p_mo
            max_payoff_month = max(max_payoff_month, p_mo)
            payoff_yrs = round(p_mo / 12.0, 1)
            payoff_cal_yr = yr_0 + ((p_mo - 1) // 12)

        per_acct_out.append(
            {
                "account_id": aid,
                "name": s.name,
                "account_type": s.account_type,
                "is_deductible_mortgage": s.is_deductible_mortgage,
                "initial_balance": round(-s.balance, 2),
                "apr_pct": round(s.apr * 100.0, 2),
                "annual_payment_nominal": round(s.annual_payment_nominal, 2),
                "monthly_payment_nominal": round(s.annual_payment_nominal / 12.0, 2),
                "principal_transfer_12m": round(s.principal_transfer_12m, 2),
                "sibling_interest_12m": round(s.sibling_interest_12m, 2),
                "is_unscheduled": is_unsched,
                "payment_below_interest": is_below_int,
                "payoff_source": payoff_source,
                "settled_at_retirement": settled_at_ret,
                "retirement_settlement_calendar_year": ret_settle_cal_yr,
                "payoff_months": eff_payoff_mo,
                "payoff_years": payoff_yrs,
                "payoff_calendar_year": payoff_cal_yr,
                "total_interest_nominal": round(total_interest_nom_by_id[aid], 2),
                "total_paid_nominal": round(total_paid_nom_by_id[aid], 2),
                "ending_balance_nominal": round(-end_b, 2) if end_b >= 0.005 else 0.0,
            }
        )

    if not has_liab:
        df_years: Optional[float] = 0.0
        df_cal_yr: Optional[int] = yr_0
    elif not all_paid or has_unsched or has_below_int:
        df_years = None
        df_cal_yr = None
    else:
        df_years = round(max_payoff_month / 12.0, 1)
        df_cal_yr = yr_0 + ((max_payoff_month - 1) // 12)

    return LiabilityPayoffPlan(
        start_year=yr_0,
        horizon_years=horizon,
        inflation_rate=inf_rate,
        has_liabilities=has_liab,
        has_unscheduled_debt=has_unsched,
        has_payment_below_interest=has_below_int,
        initial_total_liability=round(init_tot, 2),
        initial_loan_liability=round(init_loan_tot, 2),
        initial_revolving_liability=round(init_rev_tot, 2),
        debt_free_years=df_years,
        debt_free_calendar_year=df_cal_yr,
        years=tuple(years_out),
        real_liability_bal_by_year=tuple(real_liab_end),
        nominal_liability_bal_by_year=tuple(nom_liab_end),
        real_loan_outflow_by_year=tuple(real_loan_out),
        nominal_loan_outflow_by_year=tuple(nom_loan_out),
        real_cc_paydown_by_year=tuple(real_cc_pay),
        nominal_cc_paydown_by_year=tuple(nom_cc_pay),
        real_cc_retirement_settle_by_year=tuple(real_cc_ret_settle),
        nominal_cc_retirement_settle_by_year=tuple(nom_cc_ret_settle),
        real_investable_savings_by_year=tuple(real_inv_sav),
        nominal_investable_savings_by_year=tuple(nom_inv_sav),
        per_account_payoff=tuple(per_acct_out),
        accounting_prompts=tuple(prompts),
        real_deductible_mortgage_interest_by_year=tuple(real_ded_mort_int),
        nominal_deductible_mortgage_interest_by_year=tuple(nom_ded_mort_int),
    )


def resolve_household_liability_payoff_plan(
    *,
    accounts: Sequence[Mapping[str, Any]],
    cash_flow: Optional[Mapping[str, Any]] = None,
    start_year: int,
    horizon_years: int = 45,
    inflation_rate: float = 0.0,
    base_core_spend: float = 0.0,
    retirement_year_offset: int = 0,
    fallback_earned_income: float = 0.0,
    fallback_external_ret_contrib: Optional[float] = None,
    subtract_temp_interest_when_starting_estimates: bool = True,
    filing_status: str = FILING_STATUS_MARRIED_JOINT,
) -> Tuple[LiabilityPayoffPlan, List[LiabilityAccountSpec], float]:
    """
    Canonical household liability payoff plan builder shared across `lifecycle_orchestrator`,
    `lifecycle`, and `snapshot_sync` (`DRY-06`), returning `(plan, specs, permanent_core_spend)`.
    """
    cf_map = cash_flow if isinstance(cash_flow, Mapping) else {}
    debt_service_12m = (
        cf_map.get("debt_service_12m")
        if isinstance(cf_map.get("debt_service_12m"), Mapping)
        else {}
    )
    specs = extract_liability_specs_from_accounts(accounts, debt_service_12m)
    has_liabs = len(specs) > 0
    cf_source_str = str(cf_map.get("cash_flow_source") or "")
    allow_temp_sub = has_liabs and (
        subtract_temp_interest_when_starting_estimates or cf_source_str != "starting_estimates"
    )
    temp_debt_int_12m = (
        max(0.0, float(debt_service_12m.get("temporary_debt_interest_12m", 0.0) or 0.0))
        if allow_temp_sub
        else 0.0
    )
    permanent_core_spend = max(0.0, float(base_core_spend) - temp_debt_int_12m)

    inflow_bk = (
        cf_map.get("inflow_breakdown")
        if isinstance(cf_map.get("inflow_breakdown"), Mapping)
        else {}
    )
    non_ret_inflows = max(
        0.0,
        float(inflow_bk.get("earned_income", fallback_earned_income) or 0.0)
        + float(inflow_bk.get("ss_and_pension_income", 0.0) or 0.0)
        + float(inflow_bk.get("taxable_yield_income", 0.0) or 0.0),
    )
    if fallback_external_ret_contrib is not None:
        ext_ret = max(0.0, float(fallback_external_ret_contrib))
    else:
        ext_ret = max(
            0.0,
            float(inflow_bk.get("external_retirement_contributions_12m", 0.0) or 0.0),
        )
    missing_loan_prompt = debt_service_12m.get("missing_loan_account_prompt")
    plan = build_liability_payoff_plan(
        liabilities=specs,
        start_year=int(start_year),
        horizon_years=max(1, int(horizon_years)),
        inflation_rate=float(inflation_rate),
        net_non_retirement_inflows=non_ret_inflows,
        external_retirement_contributions=ext_ret,
        permanent_core_spend=permanent_core_spend,
        retirement_year_offset=max(0, int(retirement_year_offset)),
        missing_loan_account_prompt=(
            dict(missing_loan_prompt) if isinstance(missing_loan_prompt, Mapping) else None
        ),
        filing_status=filing_status,
    )
    return plan, specs, permanent_core_spend


def resolve_household_schedule_a_inputs(
    *,
    profile: Mapping[str, Any],
    cash_flow: Optional[Mapping[str, Any]],
    liab_plan: Optional[LiabilityPayoffPlan],
    start_year: int,
    horizon_years: int,
) -> Tuple[
    Optional[ScheduleADeductionInputs],
    Optional[Tuple[Tuple[int, ScheduleADeductionInputs], ...]],
]:
    """
    Canonical household Schedule A deduction resolver shared across `lifecycle_orchestrator`
    and `snapshot_sync`. Returns `(schedule_a, schedule_a_by_year)` from either:
      - `custom_override`: manual `override_*_annual` profile overrides, or
      - `from_register`: register `property_tax`, non-QCD `charity`, and `medical`/`healthcare`
        outflows (or `starting_*_annual` during pre-history bootstrap) paired with year-by-year
        IRC §163(h)(3)-capped `real_deductible_mortgage_interest_by_year` from `liab_plan`.
    """
    raw_mode = str(
        profile.get(DecumulationKeys.ITEMIZED_DEDUCTION_MODE) or DEFAULT_ITEMIZED_DEDUCTION_MODE
    ).strip().lower()
    if raw_mode == ITEMIZED_DEDUCTION_MODE_CUSTOM_OVERRIDE:
        prop_tax = max(
            0.0, float(profile.get(DecumulationKeys.OVERRIDE_PROPERTY_TAX_ANNUAL, 0.0) or 0.0)
        )
        mort_int = max(
            0.0, float(profile.get(DecumulationKeys.OVERRIDE_MORTGAGE_INTEREST_ANNUAL, 0.0) or 0.0)
        )
        charitable = max(
            0.0, float(profile.get(DecumulationKeys.OVERRIDE_CHARITABLE_ANNUAL, 0.0) or 0.0)
        )
        medical = max(
            0.0, float(profile.get(DecumulationKeys.OVERRIDE_MEDICAL_ANNUAL, 0.0) or 0.0)
        )
        if prop_tax <= 0.0 and mort_int <= 0.0 and charitable <= 0.0 and medical <= 0.0:
            return None, None
        return (
            ScheduleADeductionInputs(
                property_tax=prop_tax,
                mortgage_interest=mort_int,
                charitable=charitable,
                medical=medical,
            ),
            None,
        )

    cf_map = cash_flow if isinstance(cash_flow, Mapping) else {}
    sched_cf = (
        cf_map.get("schedule_a_deductions")
        if isinstance(cf_map.get("schedule_a_deductions"), Mapping)
        else {}
    )
    cf_source = str(cf_map.get("cash_flow_source") or "")
    use_starting = cf_source == "starting_estimates" or (
        cf_source == "empty" and bool(cf_map.get("bootstrap_eligible"))
    )
    prop_tax = max(0.0, float(sched_cf.get("property_tax_annual", 0.0) or 0.0))
    charitable = max(0.0, float(sched_cf.get("charitable_annual", 0.0) or 0.0))
    medical = max(0.0, float(sched_cf.get("medical_annual", 0.0) or 0.0))

    has_ded_mort_loan = bool(
        liab_plan is not None
        and any(bool(a.get("is_deductible_mortgage")) for a in liab_plan.per_account_payoff)
    )
    has_pos_mort_sched = bool(
        liab_plan is not None
        and any(v > 0.005 for v in liab_plan.real_deductible_mortgage_interest_by_year)
    )
    if has_pos_mort_sched and liab_plan is not None:
        by_yr: List[Tuple[int, ScheduleADeductionInputs]] = []
        for y_off in range(max(1, int(horizon_years))):
            cal_y = int(start_year) + y_off
            mi_y = liab_plan.real_deductible_mortgage_interest_for_year(cal_y)
            by_yr.append(
                (
                    cal_y,
                    ScheduleADeductionInputs(
                        property_tax=prop_tax,
                        mortgage_interest=mi_y,
                        charitable=charitable,
                        medical=medical,
                    ),
                )
            )
        fallback_sa = ScheduleADeductionInputs(
            property_tax=prop_tax,
            mortgage_interest=0.0,
            charitable=charitable,
            medical=medical,
        )
        return fallback_sa, tuple(by_yr)

    start_mi = (
        max(0.0, float(profile.get(DecumulationKeys.STARTING_MORTGAGE_INTEREST_ANNUAL, 0.0) or 0.0))
        if (use_starting and not has_ded_mort_loan)
        else 0.0
    )
    if prop_tax <= 0.0 and start_mi <= 0.0 and charitable <= 0.0 and medical <= 0.0:
        return None, None
    return (
        ScheduleADeductionInputs(
            property_tax=prop_tax,
            mortgage_interest=start_mi,
            charitable=charitable,
            medical=medical,
        ),
        None,
    )
