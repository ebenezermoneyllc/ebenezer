"""
Unit, boundary, and 6-adapter parity tests for `ebenezer/canonical_import.py` and
`ebenezer/csv_profiles.py` (Canonical Import Record & Per-Institution Profiles).
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
import pytest

from ebenezer.canonical_import import (
    CanonicalRegisterDraft,
    CanonicalSplitDraft,
    CanonicalStatementBatch,
    validate_canonical_iso_date,
)
from ebenezer.config import (
    TX_TYPE_BUY,
    TX_TYPE_CASH_IN,
    TX_TYPE_CASH_OUT,
    TX_TYPE_SELL,
    TX_TYPE_TRANSFER,
)
from ebenezer.csv_profiles import (
    CSVInstitutionProfile,
    GENERIC_COLUMN_CANDIDATES,
    detect_csv_institution_profile,
    register_csv_institution_profile,
    unregister_csv_institution_profile,
)
from ebenezer.database import (
    compute_account_ledgers,
    create_account,
    import_backup_dict,
    init_database,
    list_transactions,
    save_account_csv_mapping,
    update_user_profile,
)
from ebenezer.db.backup_validators import build_backup_canonical_batch
from ebenezer.ingestion import (
    CSVValidationError,
    import_csv_transactions,
    inspect_csv_headers_and_preview,
    sync_simplefin_transactions,
)
from ebenezer.moneydance_import import convert_moneydance_to_backup_dict
from ebenezer.ofx_parser import build_ofx_canonical_batch, import_ofx_transactions
from ebenezer.quicken_import import convert_quicken_to_backup_dict

REPO_ROOT = Path(__file__).resolve().parent.parent
INST_DIR = REPO_ROOT / "tests" / "fixtures" / "institutions"


def test_canonical_import_dataclasses_are_frozen_and_enforce_nfc_and_iso_dates() -> None:
    nfd_payee = "Cafe\u0301   Z\u006f\u0308e"
    nfd_memo = "Line 1: NFD\u0301\nLine 2: Receipt"
    nfd_ext = "EXT-\u0065\u0301-01"

    sp1 = CanonicalSplitDraft(split_order=0, amount=-60.0, category="Groceries", memo="Food\u0301")
    sp2 = CanonicalSplitDraft(split_order=1, amount=-40.0, category="Dining", memo="Tip")
    draft = CanonicalRegisterDraft(
        posted_date="2025-03-15",
        payee=nfd_payee,
        raw_statement_payee=nfd_payee,
        amount=-100.0,
        category="split",
        is_split=True,
        splits=[sp1, sp2],
        memo=nfd_memo,
        external_id=nfd_ext,
        account_id=1,
    )
    batch = CanonicalStatementBatch(
        source_format="csv",
        profile_id="generic_csv",
        rows=[draft],
        spot_prices=[("vti", "2025-03-15", 250.25)],
    )

    assert draft.payee == "Café   Zöe"  # NFC composed while preserving internal spacing
    assert draft.raw_statement_payee == "Café   Zöe"
    assert draft.memo == "Line 1: NFD́\nLine 2: Receipt"
    assert draft.external_id == "EXT-é-01"
    assert draft.tx_type == TX_TYPE_CASH_OUT
    assert draft.amount_cents == -10000
    assert draft.splits[0].memo == "Food́"
    assert batch.spot_prices == (("VTI", "2025-03-15", 250.25),)

    with pytest.raises(FrozenInstanceError):
        sp1.amount = -50.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        draft.amount = -50.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        batch.source_format = "ofx"  # type: ignore[misc]

    for bad_date in (
        None,
        "",
        "03/15/2025",
        "2025/03/15",
        "2025-3-15",
        "2025-02-29",
        "2025-03-15T00:00:00",
        20250315,
    ):
        with pytest.raises(ValueError, match="posted_date"):
            validate_canonical_iso_date(bad_date)
        with pytest.raises(ValueError, match="posted_date"):
            CanonicalRegisterDraft(posted_date=bad_date, amount=-10.0)  # type: ignore[arg-type]


def test_canonical_register_draft_split_conservation_and_unlinked_transfer_demotion() -> None:
    # Cent-exact 3-way split passes
    d_ok = CanonicalRegisterDraft(
        posted_date="2025-04-01",
        amount=-10.00,
        is_split=True,
        account_id=2,
        splits=(
            CanonicalSplitDraft(split_order=0, amount=-3.33, category="groceries"),
            CanonicalSplitDraft(split_order=1, amount=-3.33, category="dining"),
            CanonicalSplitDraft(split_order=2, amount=-3.34, category="utilities"),
        ),
    )
    assert d_ok.category == "split"
    assert d_ok.tx_type == TX_TYPE_CASH_OUT

    # ±$0.01 conservation violation rejected
    for bad_second in (-39.99, -40.01):
        with pytest.raises(ValueError, match="do not sum to parent amount"):
            CanonicalRegisterDraft(
                posted_date="2025-04-01",
                amount=-100.00,
                is_split=True,
                splits=(
                    CanonicalSplitDraft(split_order=0, amount=-60.00, category="groceries"),
                    CanonicalSplitDraft(split_order=1, amount=bad_second, category="dining"),
                ),
            )

    # Zero-dollar leg, category='split' on leg, <2 legs, is_split=False with legs, self-transfer leg
    with pytest.raises(ValueError, match="non-zero"):
        CanonicalSplitDraft(split_order=0, amount=0.0, category="groceries")
    with pytest.raises(ValueError, match="cannot have category 'split'"):
        CanonicalSplitDraft(split_order=0, amount=-10.0, category="split")
    with pytest.raises(ValueError, match="at least 2 split lines"):
        CanonicalRegisterDraft(
            posted_date="2025-04-01",
            amount=-10.0,
            is_split=True,
            splits=(CanonicalSplitDraft(split_order=0, amount=-10.0, category="groceries"),),
        )
    with pytest.raises(ValueError, match="is_split=False"):
        CanonicalRegisterDraft(
            posted_date="2025-04-01",
            amount=-20.0,
            is_split=False,
            splits=(
                CanonicalSplitDraft(split_order=0, amount=-10.0, category="groceries"),
                CanonicalSplitDraft(split_order=1, amount=-10.0, category="dining"),
            ),
        )
    with pytest.raises(ValueError, match="own parent account"):
        CanonicalRegisterDraft(
            posted_date="2025-04-01",
            amount=-20.0,
            account_id=5,
            is_split=True,
            splits=(
                CanonicalSplitDraft(split_order=0, amount=-10.0, category="groceries"),
                CanonicalSplitDraft(
                    split_order=1, amount=-10.0, category="transfer", transfer_account_id=5
                ),
            ),
        )

    # Unlinked transfer demotes to cash_in / cash_out while linked transfer stays 'transfer'
    demoted_in = CanonicalRegisterDraft(
        posted_date="2025-04-02",
        tx_type="transfer",
        amount=250.0,
        category="uncategorized",
        transfer_account_id=None,
    )
    assert demoted_in.tx_type == TX_TYPE_CASH_IN
    assert demoted_in.category == "transfer"

    demoted_rmd = CanonicalRegisterDraft(
        posted_date="2025-04-02",
        tx_type="transfer",
        amount=-5000.0,
        category="rmd",
        transfer_account_id=None,
    )
    assert demoted_rmd.tx_type == TX_TYPE_CASH_OUT
    assert demoted_rmd.category == "rmd"

    linked = CanonicalRegisterDraft(
        posted_date="2025-04-02",
        tx_type="transfer",
        amount=-250.0,
        category="transfer",
        transfer_account_id=7,
    )
    assert linked.tx_type == TX_TYPE_TRANSFER


@pytest.mark.parametrize(
    ("fixture_name", "expected_profile_id"),
    [
        ("fidelity_brokerage.csv", "fidelity_csv"),
        ("schwab_brokerage.csv", "schwab_csv"),
        ("vanguard_dual_section.csv", "vanguard_csv"),
        ("citi_card.csv", "citi_csv"),
        ("bofa_checking.csv", "bofa_csv"),
        ("amex_card.csv", "generic_csv"),
        ("capitalone_card.csv", "generic_csv"),
        ("chase_card.csv", "generic_csv"),
        ("chase_checking.csv", "generic_csv"),
        ("uniform_debit_checking.csv", "generic_csv"),
    ],
)
def test_csv_institution_profile_fingerprinting_across_fixture_corpus(
    fixture_name: str,
    expected_profile_id: str,
    tmp_path: Path,
) -> None:
    raw_text = (INST_DIR / fixture_name).read_text(encoding="utf-8")
    prof = detect_csv_institution_profile(raw_text.splitlines(keepends=True))
    assert prof.profile_id == expected_profile_id

    db_path = tmp_path / f"{fixture_name}.db"
    init_database(db_path)
    acct_type = "taxable" if "brokerage" in fixture_name or "vanguard" in fixture_name else "checking"
    acct = create_account("Target Account", acct_type, db_path=db_path)
    prev = inspect_csv_headers_and_preview(raw_text, account_id=int(acct["id"]), db_path=db_path)
    assert prev["valid"] is True
    assert prev["valid_row_count"] > 0
    imp = import_csv_transactions(int(acct["id"]), raw_text, db_path=db_path)
    assert imp["imported_count"] > 0


def test_csv_profiles_large_vanguard_holdings_fidelity_dual_fees_and_mapper_overrides(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "profiles_edge.db"
    init_database(db_path)
    brok = create_account("Brokerage", "taxable", db_path=db_path)
    bid = int(brok["id"])

    # 1. Vanguard dual-section export with 300 holdings rows (> 250-line legacy scan limit)
    vg_300 = "\n".join(
        ["Account Number,Investment Name,Symbol,Shares,Share Price,Total Value"]
        + [f"99887766,HOLDING {i},VTI,1.0,250.00,250.00" for i in range(300)]
        + [
            "",
            "Account Number,Trade Date,Settlement Date,Transaction Type,Transaction Description,Investment Name,Symbol,Shares,Share Price,Principal Amount,Commissions and Fees,Net Amount,Accrued Interest,Account Type",
            "99887766,2026-03-10,2026-03-11,Buy,Buy,VANGUARD TOTAL BOND MARKET ETF,BND,10,75.00,-750.00,0.00,-750.00,0.00,Cash",
        ]
    )
    vg_prev = inspect_csv_headers_and_preview(vg_300, account_id=bid, db_path=db_path)
    assert detect_csv_institution_profile(vg_300.splitlines(keepends=True)).profile_id == "vanguard_csv"
    assert vg_prev["preamble_rows_skipped"] == 302
    assert vg_prev["valid_row_count"] == 1
    assert vg_prev["preview_rows"][0]["tx_type"] == TX_TYPE_BUY
    assert vg_prev["preview_rows"][0]["ticker"] == "BND"

    # 2. Fidelity trade with BOTH Commission ($) and Fees ($) populated sums both fees cleanly
    fid_dual_fee = (
        "\nBrokerage\n\n"
        "Run Date,Action,Symbol,Description,Type,Quantity,Price ($),Commission ($),Fees ($),Accrued Interest ($),Amount ($),Cash Balance ($),Settlement Date\n"
        "03/12/2026,YOU SOLD VTI (Cash),VTI,VANGUARD TOTAL STK MKT ETF,Cash,-5,260.00,0.65,0.02,,1299.33,5000.00,03/13/2026\n"
    )
    fid_prev = inspect_csv_headers_and_preview(fid_dual_fee, account_id=bid, db_path=db_path)
    assert detect_csv_institution_profile(fid_dual_fee.splitlines(keepends=True)).profile_id == "fidelity_csv"
    assert fid_prev["preview_rows"][0]["tx_type"] == TX_TYPE_SELL
    assert fid_prev["preview_rows"][0]["fee"] == pytest.approx(0.67)

    # 3. Explicit column_mapping (#csv-mapper-dialog) & saved_mapping override profile defaults
    fid_override = inspect_csv_headers_and_preview(
        fid_dual_fee,
        account_id=bid,
        column_mapping={"date_col": "Settlement Date", "fee_col": "Commission ($)"},
        db_path=db_path,
    )
    assert fid_override["preview_rows"][0]["posted_date"] == "2026-03-13"
    assert fid_override["preview_rows"][0]["fee"] == pytest.approx(0.65)

    # Explicit empty-string fee_col override suppresses extra_fee_columns (`Commission ($)`)
    fid_clear_fee = inspect_csv_headers_and_preview(
        fid_dual_fee,
        account_id=bid,
        column_mapping={"fee_col": ""},
        db_path=db_path,
    )
    assert fid_clear_fee["preview_rows"][0]["fee"] == pytest.approx(0.0)

    save_account_csv_mapping(bid, {"date_col": "Settlement Date", "fee_col": ""}, db_path=db_path)
    prev_saved = inspect_csv_headers_and_preview(fid_dual_fee, account_id=bid, db_path=db_path)
    assert prev_saved["resolved_mapping"]["date_col"] == "Settlement Date"
    assert prev_saved["resolved_mapping"]["fee_col"] == ""
    assert prev_saved["preview_rows"][0]["posted_date"] == "2026-03-13"
    assert prev_saved["preview_rows"][0]["fee"] == pytest.approx(0.0)

    # 4. Omitted vs explicit $0.00 cost_basis_delta preserved across CanonicalRegisterDraft
    sh_in_csv = (
        "Date,Action,Symbol,Quantity,Price,Fee\n"
        "2026-03-14,Shares In,VTI,10,0.00,25.00\n"
    )
    brok2 = create_account("Transfer Brokerage", "taxable", db_path=db_path)
    sh_prev = inspect_csv_headers_and_preview(sh_in_csv, account_id=int(brok2["id"]), db_path=db_path)
    assert sh_prev["preview_rows"][0].get("cost_basis_delta") is None
    import_csv_transactions(int(brok2["id"]), sh_in_csv, db_path=db_path)
    stored_sh_in = list_transactions(account_id=int(brok2["id"]), db_path=db_path)[0]
    assert stored_sh_in["cost_basis_delta"] == pytest.approx(25.00)

    explicit_zero_cb = CanonicalRegisterDraft(
        posted_date="2026-03-14",
        tx_type="shares_in",
        ticker="VTI",
        shares_delta=10.0,
        price_per_share=250.0,
        cost_basis_delta=0.0,
    )
    assert explicit_zero_cb.cost_basis_delta == 0.0


def test_plug_in_custom_csv_institution_profile_requires_zero_generic_csv_edits(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "custom_prof.db"
    init_database(db_path)
    acct = create_account("Acme Custodian", "taxable", db_path=db_path)
    aid = int(acct["id"])

    custom_csv = (
        "ACME CUSTODIAN EXPORT v2\n"
        "Settle Day,Movement,Ticker Code,Units Held,Unit USD,Net USD,Narrative\n"
        "2026-04-05,Buy,VTI,4,250.00,-1000.00,Vanguard Total Market\n"
        "2026-04-06,Sweep Core,ACMECASH,1000,1.00,-1000.00,Core Sweep Allocation\n"
        "Summary Row,,,,,-1000.00,End of Statement\n"
    )

    # Without the custom profile registered, `generic_csv` rejects unknown column names
    with pytest.raises(CSVValidationError):
        import_csv_transactions(aid, custom_csv, db_path=db_path)

    acme_profile = CSVInstitutionProfile(
        profile_id="acme_custodian_csv",
        display_name="Acme Custodian CSV",
        matches_csv=lambda lines: any("acme custodian export" in ln.lower() for ln in lines[:5]),
        column_candidates={
            **GENERIC_COLUMN_CANDIDATES,
            "date_col": ("settle day",),
            "tx_type_col": ("movement",),
            "ticker_col": ("ticker code",),
            "shares_col": ("units held",),
            "price_col": ("unit usd",),
            "amount_col": ("net usd",),
            "payee_col": ("narrative",),
        },
        core_sweep_tickers=frozenset({"ACMECASH"}),
        core_sweep_phrases=("core sweep",),
        skip_footer_date_prefixes=("summary row",),
    )

    register_csv_institution_profile(acme_profile)
    try:
        assert detect_csv_institution_profile(custom_csv.splitlines(keepends=True)).profile_id == "acme_custodian_csv"
        prev = inspect_csv_headers_and_preview(custom_csv, account_id=aid, db_path=db_path)
        assert prev["preamble_rows_skipped"] == 1
        assert prev["valid_row_count"] == 1
        assert prev["preview_rows"][0]["ticker"] == "VTI"
        assert prev["preview_rows"][0]["tx_type"] == TX_TYPE_BUY

        imp = import_csv_transactions(aid, custom_csv, db_path=db_path)
        assert imp["imported_count"] == 1
    finally:
        unregister_csv_institution_profile("acme_custodian_csv")


def test_all_six_external_adapters_normalize_nfd_text_through_canonical_batch(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "six_adapters_nfc.db"
    init_database(db_path)

    nfd_cafe = "Cafe\u0301 Boulangerie"
    expected_nfc = "Café Boulangerie"

    # 1. CSV adapter
    chk_csv = create_account("CSV Checking", "checking", db_path=db_path)
    import_csv_transactions(
        chk_csv["id"],
        f"Date,Payee,Amount\n2026-03-01,{nfd_cafe},-14.50\n",
        db_path=db_path,
    )
    assert list_transactions(account_id=chk_csv["id"], db_path=db_path)[0]["payee"] == expected_nfc

    # 2. OFX adapter
    chk_ofx = create_account("OFX Checking", "checking", db_path=db_path)
    ofx_payload = (
        "<OFX><BANKMSGSRSV1><STMTTRNRS><STMTRS><BANKTRANLIST>"
        f"<STMTTRN><TRNTYPE>DEBIT<DTPOSTED>20260302<FITID>OFX-NFD-1<NAME>{nfd_cafe}<TRNAMT>-18.25</STMTTRN>"
        "</BANKTRANLIST></STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>"
    )
    ofx_batch, _ = build_ofx_canonical_batch(ofx_payload)
    assert ofx_batch.rows[0].payee == expected_nfc
    import_ofx_transactions(chk_ofx["id"], ofx_payload, db_path=db_path)
    assert list_transactions(account_id=chk_ofx["id"], db_path=db_path)[0]["payee"] == expected_nfc

    # 3. Moneydance adapter
    md_backup = convert_moneydance_to_backup_dict(
        {
            "all_items": [
                {"obj_type": "curr", "id": "usd", "currid": "USD", "dec": "2", "type": "c"},
                {"obj_type": "acct", "id": "b1", "type": "b", "name": "MD Bank", "currid": "usd"},
                {"obj_type": "acct", "id": "e1", "type": "e", "name": "Dining", "currid": "usd"},
                {
                    "obj_type": "txn",
                    "id": "t1",
                    "acctid": "b1",
                    "dt": "20260303",
                    "desc": nfd_cafe,
                    "0.acctid": "e1",
                    "0.pamt": "-2200",
                    "0.samt": "2200",
                },
            ]
        }
    )
    assert md_backup["tables"]["transactions"][0]["payee"] == expected_nfc

    # 4. Quicken adapter
    qk_backup = convert_quicken_to_backup_dict(
        f"Date,Account,Payee,Category,Amount\n2026-03-04,QK Bank,{nfd_cafe},Dining,-19.00\n"
    )
    assert qk_backup["tables"]["transactions"][0]["payee"] == expected_nfc

    # 5. SimpleFIN adapter
    update_user_profile({"enable_simplefin": True}, db_path=db_path)
    chk_sfin = create_account("SimpleFIN Checking", "checking", db_path=db_path)
    sync_simplefin_transactions(
        account_id=chk_sfin["id"],
        mock_payload={
            "accounts": [
                {
                    "id": "sf_1",
                    "name": "SimpleFIN Checking",
                    "balance": "100.00",
                    "balance-date": 1772668800,
                    "transactions": [
                        {
                            "id": "sf_tx_1",
                            "posted": "2026-03-05",
                            "amount": "-11.75",
                            "description": nfd_cafe,
                        }
                    ],
                }
            ]
        },
        db_path=db_path,
    )
    assert list_transactions(account_id=chk_sfin["id"], db_path=db_path)[0]["payee"] == expected_nfc

    # 6. ebenezer_backup_v1 adapter (both `replace` and `merge`)
    raw_bkp = {
        "schema": "ebenezer_backup_v1",
        "tables": {
            "accounts": [{"id": 1, "name": "Backup Checking", "account_type": "checking"}],
            "transactions": [
                {
                    "id": 1,
                    "account_id": 1,
                    "posted_date": "2026-03-06",
                    "tx_type": "cash_out",
                    "payee": nfd_cafe,
                    "amount": -30.0,
                    "category": "split",
                    "is_split": 1,
                }
            ],
            "transaction_splits": [
                {"transaction_id": 1, "split_order": 0, "amount": -20.0, "category": "dining", "memo": "M\u0065\u0301mo"},
                {"transaction_id": 1, "split_order": 1, "amount": -10.0, "category": "groceries"},
            ],
        },
    }
    bkp_batch, _ = build_backup_canonical_batch(
        raw_bkp["tables"]["transactions"],
        raw_bkp["tables"]["transaction_splits"],
    )
    assert bkp_batch.rows[0].payee == expected_nfc
    assert bkp_batch.rows[0].splits[0].memo == "Mémo"

    rep_db = tmp_path / "bkp_rep.db"
    init_database(rep_db)
    import_backup_dict(raw_bkp, import_mode="replace", db_path=rep_db)
    rep_tx = list_transactions(db_path=rep_db)[0]
    assert rep_tx["payee"] == expected_nfc
    assert rep_tx["splits"][0]["memo"] == "Mémo"

    mrg_db = tmp_path / "bkp_mrg.db"
    init_database(mrg_db)
    import_backup_dict(raw_bkp, import_mode="merge", db_path=mrg_db)
    mrg_tx = list_transactions(db_path=mrg_db)[0]
    assert mrg_tx["payee"] == expected_nfc
    assert mrg_tx["splits"][0]["memo"] == "Mémo"
    assert compute_account_ledgers(db_path=mrg_db)["accounts_by_id"][mrg_tx["account_id"]]["cash_balance"] == pytest.approx(-30.0)
