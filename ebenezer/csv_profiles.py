"""
Header-Fingerprinted CSV Institution Profiles & Extensible Profile Registry (`v0.9.0` Workstream 3).

Isolates institution-specific CSV layout quirks into declarative `CSVInstitutionProfile` records:
  - `fidelity_csv`: `Brokerage` preamble banner, `Run Date` > `Settlement Date`, `$1.00`-NAV core
    sweep legs (`SPAXX`, `FDRXX`, `FCASH`, `FZFXX`), dual `Fees ($)` + `Commission ($)` columns,
    and trailing quoted disclaimer / `Date downloaded` footers.
  - `schwab_csv`: `Transactions for account ...` banner, `Fees & Comm` column, 2-row DRIP legs
    (`Reinvest Dividend` cash leg + `Reinvest Shares` buy leg), and `Transactions Total` summary footer.
  - `vanguard_csv`: Dual-section `Holdings` + `Transactions` export skipping (arbitrary holdings
    table length) and `Trade Date` / `Transaction Description` / `Net Amount` / `Transaction Type` mapping.
  - `citi_csv`: `Status,Date,Description,Debit,Credit` mixed-sign `Debit` payment inflows and
    negative-`Credit` merchant refunds.
  - `bofa_csv`: `Description,,Summary Amt.` summary preamble and in-table `Beginning balance` /
    `Ending balance` snapshot rows.
  - `generic_csv`: Clean institution-free fallback for standard CSV/TSV files and explicit user
    column mappings (`#csv-mapper-dialog` and per-account `csv_column_mapping_json`).

Adding a new institution CSV requires only registering a `CSVInstitutionProfile` (plus a golden
fixture) with zero edits to `GENERIC_CSV_PROFILE` or `ebenezer/ingestion.py`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

from ebenezer.db.connection import (
    count_unquoted_tabular_delimiters,
    normalize_statement_date_str,
)
from ebenezer.text_keys import normalize_nfc_text

MAX_GENERIC_PREAMBLE_NON_EMPTY_LINES = 15

GENERIC_COLUMN_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "date_col": (
        "date",
        "posted_date",
        "transaction date",
        "posting date",
        "trade date",
        "settlement date",
        "post date",
        "trans date",
        "trans. date",
    ),
    "payee_col": (
        "payee",
        "description",
        "merchant",
        "name",
        "security description",
        "memo_payee",
        "original description",
        "transaction description",
    ),
    "amount_col": (
        "amount",
        "net amount",
        "transaction amount",
        "value",
        "total amount",
    ),
    "debit_col": (
        "debit",
        "withdrawal",
        "outflow",
        "amount debit",
        "debit amount",
        "withdrawals",
    ),
    "credit_col": (
        "credit",
        "deposit",
        "inflow",
        "amount credit",
        "credit amount",
        "deposits",
    ),
    "tx_type_col": ("action", "tx_type", "activity", "transaction action"),
    "ticker_col": ("ticker", "symbol", "security"),
    "shares_col": ("shares", "quantity", "qty", "units", "shares_delta"),
    "price_col": (
        "price",
        "price_per_share",
        "trade price",
        "unit price",
        "share price",
    ),
    "fee_col": (
        "fee",
        "commission",
        "fees",
        "commissions and fees",
    ),
    "category_col": ("category", "type", "transaction type"),
    "memo_col": ("memo", "notes", "note", "details"),
    "external_id_col": ("external_id", "id", "fitid", "reference", "transaction id"),
    "recurrence_years_col": ("recurrence_years", "capex_cycle_years"),
    "account_col": ("account", "account name", "account_name", "register", "account title"),
    "account_type_col": (
        "account_type",
        "account type",
        "acct_type",
        "tax bucket",
        "account category",
    ),
}


def parse_candidate_header_cells(raw_line: str) -> Optional[Tuple[str, List[str]]]:
    """Parses one non-empty candidate header line using quote-aware comma/tab sniffing."""
    tabs, commas = count_unquoted_tabular_delimiters(raw_line)
    delims = ["\t", ","] if (tabs > 0 and tabs >= commas) else ([",", "\t"] if tabs > 0 else [","])
    for d_ch in delims:
        try:
            row = next(csv.reader([raw_line], delimiter=d_ch))
        except (StopIteration, csv.Error):
            continue
        cleaned = [
            normalize_nfc_text(c).lstrip("\ufeff").strip()
            for c in row
            if normalize_nfc_text(c).lstrip("\ufeff").strip()
        ]
        if cleaned:
            return d_ch, cleaned
    return None


def auto_detect_column(headers: Sequence[str], candidates: Tuple[str, ...]) -> str:
    """Case-insensitively selects the first matching header from `candidates`."""
    lower_to_orig = {h.strip().lower(): h for h in headers}
    for cand in candidates:
        if cand in lower_to_orig:
            return lower_to_orig[cand]
    return ""


def parse_bool_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    return str(val).strip().lower() in {"true", "1", "yes", "on"}


@dataclass(frozen=True)
class CSVInstitutionProfile:
    """Declarative specification for one CSV institution profile."""

    profile_id: str
    display_name: str
    matches_csv: Callable[[Sequence[str]], bool]
    column_candidates: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)
    locate_header_offset: Optional[Callable[[Sequence[str]], Optional[int]]] = None
    allow_mixed_sign_debit_inflow: bool = False
    extra_fee_columns: Tuple[str, ...] = ()
    zero_share_cash_dividend_actions: FrozenSet[str] = frozenset()
    core_sweep_tickers: FrozenSet[str] = frozenset()
    core_sweep_phrases: Tuple[str, ...] = ()
    skip_balance_summary_prefixes: Tuple[str, ...] = ()
    skip_footer_date_prefixes: Tuple[str, ...] = ()
    skip_unparseable_trailing_disclaimer_rows: bool = False

    def candidates_for(self, col_key: str) -> Tuple[str, ...]:
        if col_key in self.column_candidates:
            return tuple(self.column_candidates[col_key])
        return GENERIC_COLUMN_CANDIDATES.get(col_key, ())

    def matches_header_cells(self, cells: Sequence[str]) -> bool:
        if not auto_detect_column(cells, self.candidates_for("date_col")):
            return False
        return any(
            bool(auto_detect_column(cells, self.candidates_for(k)))
            for k in (
                "amount_col",
                "debit_col",
                "credit_col",
                "payee_col",
                "ticker_col",
                "shares_col",
            )
        )

    def should_skip_raw_row(
        self,
        *,
        raw_date: str,
        raw_payee: str,
        raw_amt: str,
        raw_debit: str,
        raw_credit: str,
        raw_shares: str,
        has_prior_valid_rows: bool,
    ) -> bool:
        raw_date_l = raw_date.strip().lower()
        raw_payee_l = raw_payee.strip().lower()
        has_no_amt_or_shares = not (raw_amt or raw_debit or raw_credit or raw_shares)

        if self.skip_balance_summary_prefixes and has_no_amt_or_shares:
            if raw_date_l.startswith(self.skip_balance_summary_prefixes) or raw_payee_l.startswith(
                self.skip_balance_summary_prefixes
            ):
                return True

        if has_prior_valid_rows and not raw_shares:
            if self.skip_footer_date_prefixes and raw_date_l.startswith(self.skip_footer_date_prefixes):
                return True
            if self.skip_unparseable_trailing_disclaimer_rows and has_no_amt_or_shares:
                if not raw_date:
                    return True
                try:
                    normalize_statement_date_str(raw_date)
                except ValueError:
                    return True
        return False

    def is_zero_share_cash_dividend_leg(
        self,
        *,
        raw_action: str,
        amount_val: Optional[float],
    ) -> bool:
        if not self.zero_share_cash_dividend_actions:
            return False
        act_l = (raw_action or "").strip().lower()
        return (
            act_l in self.zero_share_cash_dividend_actions
            and amount_val is not None
            and float(amount_val) > 0.0
        )

    def should_skip_core_sweep_row(
        self,
        *,
        ticker: str,
        shares_val: Optional[float],
        price_val: float,
        amount_val: Optional[float],
        raw_action: str,
        raw_payee: str,
    ) -> bool:
        if not self.core_sweep_tickers or ticker not in self.core_sweep_tickers:
            return False
        if shares_val is None or abs(float(shares_val)) <= 0.0:
            return False
        if abs(price_val - 1.0) >= 1e-4:
            return False
        if amount_val is None or abs(abs(float(shares_val)) - abs(float(amount_val))) > 0.01:
            return False
        sweep_desc = f"{raw_action} {raw_payee}".lower()
        return any(phrase in sweep_desc for phrase in self.core_sweep_phrases)


def _iter_non_empty_lines(
    physical_lines: Sequence[str],
    *,
    limit: Optional[int] = None,
) -> List[Tuple[int, str]]:
    out: List[Tuple[int, str]] = []
    for idx, ln in enumerate(physical_lines):
        if ln.strip():
            out.append((idx, ln))
            if limit is not None and len(out) >= limit:
                break
    return out


def _lower_cell_set(raw_line: str) -> Set[str]:
    parsed = parse_candidate_header_cells(raw_line)
    if parsed is None:
        return set()
    return {c.strip().lower() for c in parsed[1]}


# ---------------------------------------------------------------------------
# Institution Fingerprint & Section Locator Predicates
# ---------------------------------------------------------------------------

def _is_vanguard_holdings_header(lower_cells: Set[str]) -> bool:
    return {
        "account number",
        "investment name",
        "symbol",
        "shares",
        "share price",
        "total value",
    }.issubset(lower_cells)


def _is_vanguard_tx_header(lower_cells: Set[str]) -> bool:
    return {
        "trade date",
        "transaction type",
        "transaction description",
        "net amount",
    }.issubset(lower_cells) or {
        "account number",
        "trade date",
        "settlement date",
        "transaction description",
    }.issubset(lower_cells)


def _matches_vanguard_csv(physical_lines: Sequence[str]) -> bool:
    for _, ln in _iter_non_empty_lines(physical_lines):
        cells = _lower_cell_set(ln)
        if _is_vanguard_holdings_header(cells) or _is_vanguard_tx_header(cells):
            return True
    return False


def _locate_vanguard_header_offset(physical_lines: Sequence[str]) -> Optional[int]:
    for idx, ln in _iter_non_empty_lines(physical_lines):
        cells = _lower_cell_set(ln)
        if _is_vanguard_holdings_header(cells):
            continue
        if _is_vanguard_tx_header(cells):
            return idx
    return None


def _is_fidelity_explicit_header(lower_cells: Set[str]) -> bool:
    if "run date" in lower_cells and "settlement date" in lower_cells:
        return True
    if "price ($)" in lower_cells and "amount ($)" in lower_cells:
        return True
    if "cash balance ($)" in lower_cells and "action" in lower_cells:
        return True
    return False


def _matches_fidelity_csv(physical_lines: Sequence[str]) -> bool:
    sample = _iter_non_empty_lines(physical_lines, limit=30)
    saw_brokerage_banner = False
    saw_simplified_fidelity_header = False
    for _, ln in sample[:8]:
        stripped = ln.strip().strip('"').strip().lower()
        if stripped == "brokerage":
            saw_brokerage_banner = True
        cells = _lower_cell_set(ln)
        if _is_fidelity_explicit_header(cells):
            return True
        if (
            {"date", "action", "symbol", "description", "quantity", "price", "amount"}.issubset(cells)
            and "fees & comm" not in cells
        ):
            saw_simplified_fidelity_header = True
    if saw_brokerage_banner or saw_simplified_fidelity_header:
        joined_lower = "\n".join(ln.lower() for _, ln in sample)
        fidelity_markers = (
            "fidelity",
            "spaxx",
            "fdrxx",
            "fcash",
            "fzfxx",
            "redemption from core account",
            "prospectus under separate cover",
            "date downloaded",
        )
        if any(m in joined_lower for m in fidelity_markers):
            return True
    return False


def _matches_schwab_csv(physical_lines: Sequence[str]) -> bool:
    for _, ln in _iter_non_empty_lines(physical_lines, limit=10):
        norm_banner = " ".join(ln.strip().strip('"').lower().split())
        if norm_banner.startswith("transactions for account"):
            return True
        cells = _lower_cell_set(ln)
        if "fees & comm" in cells and {"date", "action", "symbol", "amount"}.issubset(cells):
            return True
    return False


def _matches_citi_csv(physical_lines: Sequence[str]) -> bool:
    for _, ln in _iter_non_empty_lines(physical_lines, limit=10):
        cells = _lower_cell_set(ln)
        if {"status", "date", "description", "debit", "credit"}.issubset(cells):
            return True
    return False


def _matches_bofa_csv(physical_lines: Sequence[str]) -> bool:
    for _, ln in _iter_non_empty_lines(physical_lines, limit=15):
        cells = _lower_cell_set(ln)
        if "summary amt." in cells and "description" in cells:
            return True
        if {"date", "description", "amount", "running bal."}.issubset(cells):
            return True
    return False


# ---------------------------------------------------------------------------
# Built-In Institution Profiles & Fallback Profile
# ---------------------------------------------------------------------------

FIDELITY_CSV_PROFILE = CSVInstitutionProfile(
    profile_id="fidelity_csv",
    display_name="Fidelity Brokerage CSV",
    matches_csv=_matches_fidelity_csv,
    column_candidates={
        **GENERIC_COLUMN_CANDIDATES,
        "date_col": ("run date", "date", "settlement date"),
        "payee_col": ("description", *GENERIC_COLUMN_CANDIDATES["payee_col"]),
        "amount_col": ("amount ($)", "amount", *GENERIC_COLUMN_CANDIDATES["amount_col"]),
        "tx_type_col": ("action", *GENERIC_COLUMN_CANDIDATES["tx_type_col"]),
        "ticker_col": ("symbol", *GENERIC_COLUMN_CANDIDATES["ticker_col"]),
        "shares_col": ("quantity", *GENERIC_COLUMN_CANDIDATES["shares_col"]),
        "price_col": ("price ($)", "price", *GENERIC_COLUMN_CANDIDATES["price_col"]),
        "fee_col": ("fees ($)", "commission ($)", "fees", "commission"),
        "category_col": ("type", *GENERIC_COLUMN_CANDIDATES["category_col"]),
    },
    extra_fee_columns=("commission ($)",),
    core_sweep_tickers=frozenset({"SPAXX", "FDRXX", "FCASH", "FZFXX"}),
    core_sweep_phrases=("core account", "prospectus under separate cover"),
    skip_footer_date_prefixes=("date downloaded",),
    skip_unparseable_trailing_disclaimer_rows=True,
)

SCHWAB_CSV_PROFILE = CSVInstitutionProfile(
    profile_id="schwab_csv",
    display_name="Charles Schwab Brokerage CSV",
    matches_csv=_matches_schwab_csv,
    column_candidates={
        **GENERIC_COLUMN_CANDIDATES,
        "date_col": ("date", *GENERIC_COLUMN_CANDIDATES["date_col"]),
        "payee_col": ("description", *GENERIC_COLUMN_CANDIDATES["payee_col"]),
        "amount_col": ("amount", *GENERIC_COLUMN_CANDIDATES["amount_col"]),
        "tx_type_col": ("action", *GENERIC_COLUMN_CANDIDATES["tx_type_col"]),
        "ticker_col": ("symbol", *GENERIC_COLUMN_CANDIDATES["ticker_col"]),
        "shares_col": ("quantity", *GENERIC_COLUMN_CANDIDATES["shares_col"]),
        "price_col": ("price", *GENERIC_COLUMN_CANDIDATES["price_col"]),
        "fee_col": ("fees & comm", *GENERIC_COLUMN_CANDIDATES["fee_col"]),
    },
    zero_share_cash_dividend_actions=frozenset({"reinvest dividend", "cash dividend"}),
    skip_footer_date_prefixes=("transactions total", "total"),
)

VANGUARD_CSV_PROFILE = CSVInstitutionProfile(
    profile_id="vanguard_csv",
    display_name="Vanguard Brokerage CSV",
    matches_csv=_matches_vanguard_csv,
    locate_header_offset=_locate_vanguard_header_offset,
    column_candidates={
        **GENERIC_COLUMN_CANDIDATES,
        "date_col": ("trade date", "settlement date", *GENERIC_COLUMN_CANDIDATES["date_col"]),
        "payee_col": ("transaction description", "investment name", *GENERIC_COLUMN_CANDIDATES["payee_col"]),
        "amount_col": ("net amount", "principal amount", *GENERIC_COLUMN_CANDIDATES["amount_col"]),
        "ticker_col": ("symbol", *GENERIC_COLUMN_CANDIDATES["ticker_col"]),
        "shares_col": ("shares", *GENERIC_COLUMN_CANDIDATES["shares_col"]),
        "price_col": ("share price", *GENERIC_COLUMN_CANDIDATES["price_col"]),
        "fee_col": ("commissions and fees", *GENERIC_COLUMN_CANDIDATES["fee_col"]),
        "category_col": ("transaction type", *GENERIC_COLUMN_CANDIDATES["category_col"]),
    },
)

CITI_CSV_PROFILE = CSVInstitutionProfile(
    profile_id="citi_csv",
    display_name="Citi Credit Card CSV",
    matches_csv=_matches_citi_csv,
    column_candidates={
        **GENERIC_COLUMN_CANDIDATES,
        "date_col": ("date", *GENERIC_COLUMN_CANDIDATES["date_col"]),
        "payee_col": ("description", *GENERIC_COLUMN_CANDIDATES["payee_col"]),
        "debit_col": ("debit", *GENERIC_COLUMN_CANDIDATES["debit_col"]),
        "credit_col": ("credit", *GENERIC_COLUMN_CANDIDATES["credit_col"]),
    },
    allow_mixed_sign_debit_inflow=True,
)

BOFA_CSV_PROFILE = CSVInstitutionProfile(
    profile_id="bofa_csv",
    display_name="Bank of America Checking/Savings CSV",
    matches_csv=_matches_bofa_csv,
    column_candidates={
        **GENERIC_COLUMN_CANDIDATES,
        "date_col": ("date", *GENERIC_COLUMN_CANDIDATES["date_col"]),
        "payee_col": ("description", *GENERIC_COLUMN_CANDIDATES["payee_col"]),
        "amount_col": ("amount", *GENERIC_COLUMN_CANDIDATES["amount_col"]),
    },
    skip_balance_summary_prefixes=("beginning balance", "ending balance"),
)

GENERIC_CSV_PROFILE = CSVInstitutionProfile(
    profile_id="generic_csv",
    display_name="Generic CSV / TSV",
    matches_csv=lambda _lines: True,
    column_candidates=GENERIC_COLUMN_CANDIDATES,
)

_BUILTIN_INSTITUTION_PROFILES: Tuple[CSVInstitutionProfile, ...] = (
    VANGUARD_CSV_PROFILE,
    FIDELITY_CSV_PROFILE,
    SCHWAB_CSV_PROFILE,
    CITI_CSV_PROFILE,
    BOFA_CSV_PROFILE,
)

_CUSTOM_INSTITUTION_PROFILES: List[CSVInstitutionProfile] = []


def get_csv_institution_profiles() -> Tuple[CSVInstitutionProfile, ...]:
    """Returns registered institution profiles in match priority order (excluding `generic_csv`)."""
    return (*_CUSTOM_INSTITUTION_PROFILES, *_BUILTIN_INSTITUTION_PROFILES)


def register_csv_institution_profile(profile: CSVInstitutionProfile) -> None:
    """Registers an additional `CSVInstitutionProfile` ahead of `generic_csv` with zero core edits."""
    if not isinstance(profile, CSVInstitutionProfile):
        raise TypeError("profile must be a CSVInstitutionProfile instance.")
    if not profile.profile_id or profile.profile_id == GENERIC_CSV_PROFILE.profile_id:
        raise ValueError("Custom CSV institution profile requires a distinct non-empty profile_id.")
    _CUSTOM_INSTITUTION_PROFILES[:] = [
        p for p in _CUSTOM_INSTITUTION_PROFILES if p.profile_id != profile.profile_id
    ]
    _CUSTOM_INSTITUTION_PROFILES.append(profile)


def unregister_csv_institution_profile(profile_id: str) -> None:
    """Removes a dynamically registered `CSVInstitutionProfile` by `profile_id`."""
    _CUSTOM_INSTITUTION_PROFILES[:] = [
        p for p in _CUSTOM_INSTITUTION_PROFILES if p.profile_id != profile_id
    ]


def detect_csv_institution_profile(physical_lines: Sequence[str]) -> CSVInstitutionProfile:
    """Fingerprints CSV/TSV lines against registered institution profiles, falling back to `generic_csv`."""
    for profile in get_csv_institution_profiles():
        if profile.matches_csv(physical_lines):
            return profile
    return GENERIC_CSV_PROFILE


def resolve_profile_column_mapping(
    headers: Sequence[str],
    *,
    profile: CSVInstitutionProfile = GENERIC_CSV_PROFILE,
    explicit_mapping: Optional[Mapping[str, Any]] = None,
    saved_mapping: Optional[Mapping[str, Any]] = None,
    multi_account_mode: bool = False,
) -> Dict[str, str]:
    """
    Resolves canonical CSV column roles for `headers`, preserving strict user override precedence:
      1. Explicit `column_mapping` from `#csv-mapper-dialog` / API request.
      2. Saved per-account `csv_column_mapping_json` (`saved_mapping`).
      3. Matched `CSVInstitutionProfile` column candidates.
    """
    header_lookup = {h.strip(): h for h in headers}
    lower_lookup = {h.strip().lower(): h for h in headers}

    def _match_header(col_name: Optional[Any]) -> str:
        if col_name is None:
            return ""
        s = str(col_name).strip()
        if not s:
            return ""
        if s in header_lookup:
            return header_lookup[s]
        if s.lower() in lower_lookup:
            return lower_lookup[s.lower()]
        return ""

    def _resolve_col(col_key: str) -> str:
        if (
            explicit_mapping is not None
            and col_key in explicit_mapping
            and explicit_mapping[col_key] is not None
        ):
            raw_exp = str(explicit_mapping[col_key]).strip()
            return _match_header(raw_exp) if raw_exp else ""
        if (
            saved_mapping
            and col_key in saved_mapping
            and saved_mapping[col_key] is not None
        ):
            raw_saved = str(saved_mapping[col_key]).strip()
            if not raw_saved:
                return ""
            matched = _match_header(raw_saved)
            if matched:
                return matched
        return auto_detect_column(headers, profile.candidates_for(col_key))

    if (
        explicit_mapping is not None
        and "account_col" in explicit_mapping
        and explicit_mapping["account_col"] is not None
    ):
        raw_exp_acct = str(explicit_mapping["account_col"]).strip()
        resolved_acct_col = _match_header(raw_exp_acct) if raw_exp_acct else ""
    elif multi_account_mode:
        resolved_acct_col = auto_detect_column(headers, profile.candidates_for("account_col"))
    else:
        resolved_acct_col = ""

    if (
        explicit_mapping is not None
        and "account_type_col" in explicit_mapping
        and explicit_mapping["account_type_col"] is not None
    ):
        raw_exp_type = str(explicit_mapping["account_type_col"]).strip()
        detected_acct_type_col = _match_header(raw_exp_type) if raw_exp_type else ""
    elif multi_account_mode or bool(resolved_acct_col):
        detected_acct_type_col = auto_detect_column(
            headers, profile.candidates_for("account_type_col")
        )
    else:
        detected_acct_type_col = ""

    resolved = {
        "date_col": _resolve_col("date_col"),
        "payee_col": _resolve_col("payee_col"),
        "amount_col": _resolve_col("amount_col"),
        "debit_col": _resolve_col("debit_col"),
        "credit_col": _resolve_col("credit_col"),
        "tx_type_col": _resolve_col("tx_type_col"),
        "ticker_col": _resolve_col("ticker_col"),
        "shares_col": _resolve_col("shares_col"),
        "price_col": _resolve_col("price_col"),
        "fee_col": _resolve_col("fee_col"),
        "category_col": _resolve_col("category_col"),
        "memo_col": _resolve_col("memo_col"),
        "external_id_col": _resolve_col("external_id_col"),
        "recurrence_years_col": _resolve_col("recurrence_years_col"),
        "account_col": resolved_acct_col,
        "account_type_col": detected_acct_type_col,
    }

    has_explicit_amt = explicit_mapping is not None and any(
        k in explicit_mapping for k in ("amount_col", "debit_col", "credit_col")
    )
    if (
        not has_explicit_amt
        and not resolved["amount_col"]
        and not (resolved["debit_col"] or resolved["credit_col"])
    ):
        resolved["amount_col"] = auto_detect_column(headers, profile.candidates_for("amount_col"))
        resolved["debit_col"] = auto_detect_column(headers, profile.candidates_for("debit_col"))
        resolved["credit_col"] = auto_detect_column(headers, profile.candidates_for("credit_col"))

    if (
        explicit_mapping is not None
        and "invert_sign" in explicit_mapping
        and explicit_mapping["invert_sign"] is not None
    ):
        invert_flag = parse_bool_flag(explicit_mapping["invert_sign"])
    elif saved_mapping and "invert_sign" in saved_mapping and saved_mapping["invert_sign"] is not None:
        invert_flag = parse_bool_flag(saved_mapping["invert_sign"])
    else:
        invert_flag = False
    resolved["invert_sign"] = "true" if invert_flag else "false"
    return resolved


def locate_profile_header_line_offset(
    physical_lines: Sequence[str],
    *,
    profile: CSVInstitutionProfile,
    explicit_mapping: Optional[Mapping[str, Any]],
    saved_mapping: Optional[Mapping[str, Any]],
    multi_account_mode: bool,
) -> int:
    """
    Locates the physical 0-based header row index for `profile`, honoring explicit/saved mappings
    when Row 1 matches directly, custom profile section locators (e.g. `vanguard_csv`), and up-to-15
    non-empty preamble banner rows.
    """
    non_empty = _iter_non_empty_lines(physical_lines, limit=MAX_GENERIC_PREAMBLE_NON_EMPTY_LINES)
    if not non_empty:
        return 0

    first_idx, first_line = non_empty[0]
    parsed_first = parse_candidate_header_cells(first_line)
    if parsed_first is not None and (explicit_mapping or saved_mapping):
        _, first_cells = parsed_first
        probe_res = resolve_profile_column_mapping(
            first_cells,
            profile=profile,
            explicit_mapping=explicit_mapping,
            saved_mapping=saved_mapping,
            multi_account_mode=multi_account_mode,
        )
        has_mapped_other = bool(
            probe_res["amount_col"]
            or probe_res["debit_col"]
            or probe_res["credit_col"]
            or probe_res["payee_col"]
            or (probe_res["ticker_col"] and probe_res["shares_col"])
        )
        if probe_res["date_col"] and has_mapped_other:
            return first_idx

    if profile.locate_header_offset is not None:
        prof_offset = profile.locate_header_offset(physical_lines)
        if prof_offset is not None:
            return prof_offset

    if parsed_first is not None and profile.matches_header_cells(parsed_first[1]):
        return first_idx

    for cand_idx, cand_line in non_empty[1:]:
        parsed_cand = parse_candidate_header_cells(cand_line)
        if parsed_cand is None:
            continue
        _, cand_cells = parsed_cand
        if len(cand_cells) >= 3 and profile.matches_header_cells(cand_cells):
            return cand_idx

    return first_idx


__all__ = [
    "BOFA_CSV_PROFILE",
    "CITI_CSV_PROFILE",
    "CSVInstitutionProfile",
    "FIDELITY_CSV_PROFILE",
    "GENERIC_COLUMN_CANDIDATES",
    "GENERIC_CSV_PROFILE",
    "MAX_GENERIC_PREAMBLE_NON_EMPTY_LINES",
    "SCHWAB_CSV_PROFILE",
    "VANGUARD_CSV_PROFILE",
    "auto_detect_column",
    "detect_csv_institution_profile",
    "get_csv_institution_profiles",
    "locate_profile_header_line_offset",
    "parse_bool_flag",
    "parse_candidate_header_cells",
    "register_csv_institution_profile",
    "resolve_profile_column_mapping",
    "unregister_csv_institution_profile",
]
