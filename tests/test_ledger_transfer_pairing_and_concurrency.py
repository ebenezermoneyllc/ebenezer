"""
Batch 2B Anti-Regression Oracles & Class-Level Guards:
  - 1-to-1 coverage for all 15 defect IDs (`P0-01`, `P0-02`, `P0-03`, `P1-01`, `P1-02`,
    `P1-03`, `P1-04`, `P1-05`, `P1-07`, `P1-10`, `P1-11`, `P1-32`, `P1-33`, `P2-01`, `P2-02`).
  - Class Guard 1: Inbound vs. outbound split retirement distribution parity (`rmd`,
    Beneficiary `rmd`, `roth_conversion`, `sepp_distribution`) across telemetry & buckets.
  - Class Guard 2: Statement reconcile basis conservation (`target_basis - curr_basis`),
    historical `as_of_date` share/basis/quote scoping, counterpart `reconciled` protection,
    and `restore_transaction` mirror unwinding.
  - Class Guard 3: Universal stale `expected_version` / `expected_versions` -> `HTTP 409`
    concurrency matrix across profile, snapshot export, accounts, download metadata,
    transactions, split parents, CapEx, portfolio strategies, and bulk register actions.
  - Class Guard 4: Zero-leak `ResourceWarning` check for `create_pre_migration_backup`.
"""

from __future__ import annotations
from ebenezer.finance.date_utils import eastern_today

from contextlib import closing
from datetime import date, timedelta
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from ebenezer import database as db_mod
from ebenezer.config import PRIMARY_PORTFOLIO_ID, DecumulationKeys
from ebenezer.db.categories_and_payees import CANONICAL_NON_SPEND_SEED_KEYS
from ebenezer.database import (
    ConflictError,
    apply_category_consolidation,
    compute_account_ledgers,
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    create_account,
    create_capex_item,
    create_portfolio,
    create_quick_start_accounts_batch,
    create_transaction,
    delete_account,
    delete_category_rule,
    export_backup_dict,
    format_category_display_label,
    get_db_connection,
    get_latest_and_prev_ticker_prices,
    get_portfolio,
    get_user_profile,
    import_backup_dict,
    import_statement_transaction,
    init_database,
    list_accounts,
    list_capex_items,
    list_transactions,
    preview_account_reconcile,
    preview_category_consolidation,
    reconcile_account,
    record_account_download_metadata,
    restore_transaction,
    update_account,
    update_transaction,
    update_user_profile,
)
from ebenezer.moneydance_import import convert_moneydance_to_backup_dict


def _get_tx(tx_id: int, db_path: Path):
    return next(
        (
            t
            for t in list_transactions(include_superseded=True, db_path=db_path)
            if int(t["id"]) == int(tx_id)
        ),
        None,
    )


def _ytd_safe_dates() -> tuple[int, str, str, str]:
    """Returns `(cur_yr, prior_dec31, ytd_dt1, ytd_dt2)` strictly within `cur_yr` and `<= today`."""
    today = eastern_today()
    cur_yr = today.year
    prior_dec31 = f"{cur_yr - 1}-12-31"
    jan1 = date(cur_yr, 1, 1)
    dt1 = min(today, jan1 + timedelta(days=min(5, (today - jan1).days)))
    dt2 = min(today, jan1 + timedelta(days=min(10, (today - jan1).days)))
    return cur_yr, prior_dec31, dt1.isoformat(), dt2.isoformat()


def _seed_pair_check_and_iras(db_path: Path, cur_yr: int, prior_dec31: str) -> dict[str, int]:
    update_user_profile(
        {
            "birth_year": cur_yr - 74,
            "retirement_age": 65,
            "is_retired": True,
            "filing_status": "single",
        },
        db_path=db_path,
    )
    chk = create_account(name="Checking", account_type="checking", owner="person_1", db_path=db_path)
    trad = create_account(name="Trad IRA", account_type="traditional", owner="person_1", db_path=db_path)
    ben = create_account(
        name="Inherited IRA",
        account_type="traditional",
        owner="person_1",
        is_inherited=True,
        inherited_rule="ten_year_annual_rmd",
        inherited_death_year=cur_yr - 2,
        inherited_final_year=cur_yr + 8,
        inherited_initial_divisor=20.0,
        db_path=db_path,
    )
    roth = create_account(name="Roth IRA", account_type="roth", owner="person_1", db_path=db_path)
    tax = create_account(name="Brokerage", account_type="taxable", owner="person_1", db_path=db_path)

    for aid, bal in (
        (chk["id"], 20_000.0),
        (trad["id"], 400_000.0),
        (ben["id"], 100_000.0),
        (roth["id"], 50_000.0),
        (tax["id"], 50_000.0),
    ):
        create_transaction(
            account_id=aid,
            posted_date=prior_dec31,
            tx_type="opening_cash",
            payee="Opening Balance",
            amount=bal,
            db_path=db_path,
        )
    return {
        "chk": int(chk["id"]),
        "trad": int(trad["id"]),
        "ben": int(ben["id"]),
        "roth": int(roth["id"]),
        "tax": int(tax["id"]),
    }


# ---------------------------------------------------------------------------
# P0-01 + Class Guard 1: Inbound vs. Outbound Split Retirement Parity
# ---------------------------------------------------------------------------


def test_p0_01_inbound_vs_outbound_split_retirement_distribution_parity(tmp_path: Path):
    """
    P0-01 + Class Guard 1:
    Verifies inbound split deposits into checking/taxable preserve `_RETIREMENT_DISTRIBUTION_CATEGORIES`
    (`rmd`, Beneficiary `rmd`, `roth_conversion`, `sepp_distribution`) on negative IRA mirror rows
    across creation, split updates, and `restore_transaction`, matching outbound IRA splits identically
    in `compute_register_cash_flow_telemetry` and `compute_portfolio_buckets`.
    """
    cur_yr, prior_dec31, ytd_dt1, ytd_dt2 = _ytd_safe_dates()

    db_in = tmp_path / "inbound_splits.db"
    db_out = tmp_path / "outbound_splits.db"
    init_database(db_path=db_in)
    init_database(db_path=db_out)

    ids_in = _seed_pair_check_and_iras(db_in, cur_yr, prior_dec31)
    ids_out = _seed_pair_check_and_iras(db_out, cur_yr, prior_dec31)

    # DB A (Inbound): split entries created on Checking / Roth / Taxable pulling from IRAs
    in_rmd_tx = create_transaction(
        account_id=ids_in["chk"],
        posted_date=ytd_dt1,
        tx_type="cash_in",
        payee="Inbound IRA & Ben RMD Split",
        amount=8_500.0,
        splits=[
            {"category": "rmd", "amount": 5_000.0, "transfer_account_id": ids_in["trad"], "memo": "Trad RMD"},
            {"category": "rmd", "amount": 2_000.0, "transfer_account_id": ids_in["ben"], "memo": "Ben RMD"},
            {"category": "sepp_distribution", "amount": 1_000.0, "transfer_account_id": ids_in["trad"], "memo": "SEPP"},
            {"category": "other_inflow", "amount": 500.0, "memo": "Bonus interest"},
        ],
        db_path=db_in,
    )
    # Also update a split row in-place (changing amount and adding a non-retirement transfer leg)
    in_conv_tx = create_transaction(
        account_id=ids_in["roth"],
        posted_date=ytd_dt1,
        tx_type="cash_in",
        payee="Inbound Roth Conversion Split",
        amount=10_500.0,
        splits=[
            {"category": "roth_conversion", "amount": 9_000.0, "transfer_account_id": ids_in["trad"]},
            {"category": "transfer", "amount": 1_500.0, "transfer_account_id": ids_in["tax"]},
        ],
        db_path=db_in,
    )
    # Update split amount from 9000 -> 10000 and 1500 -> 500; verify UPDATE mirror branch keeps category
    update_transaction(
        in_conv_tx["id"],
        {
            "splits": [
                {"category": "roth_conversion", "amount": 10_000.0, "transfer_account_id": ids_in["trad"]},
                {"category": "groceries", "amount": 500.0},
            ],
        },
        expected_version=in_conv_tx["version"],
        db_path=db_in,
    )
    # Fix amounts cleanly so tax_in stays neutral: keep a pure transfer of $500 from taxable
    update_transaction(
        in_conv_tx["id"],
        {
            "splits": [
                {"category": "roth_conversion", "amount": 10_000.0, "transfer_account_id": ids_in["trad"]},
                {"category": "transfer", "amount": 500.0, "transfer_account_id": ids_in["tax"]},
            ],
        },
        expected_version=in_conv_tx["version"] + 1,
        db_path=db_in,
    )

    # DB B (Outbound): mirror equivalents created directly from Trad IRA / Inherited IRA
    create_transaction(
        account_id=ids_out["trad"],
        posted_date=ytd_dt1,
        tx_type="cash_out",
        payee="Outbound Trad Distributions",
        amount=-16_000.0,
        splits=[
            {"category": "rmd", "amount": -5_000.0, "transfer_account_id": ids_out["chk"]},
            {"category": "sepp_distribution", "amount": -1_000.0, "transfer_account_id": ids_out["chk"]},
            {"category": "roth_conversion", "amount": -10_000.0, "transfer_account_id": ids_out["roth"]},
        ],
        db_path=db_out,
    )
    create_transaction(
        account_id=ids_out["ben"],
        posted_date=ytd_dt1,
        tx_type="cash_out",
        payee="Outbound Ben RMD",
        amount=-2_500.0,
        splits=[
            {"category": "rmd", "amount": -2_000.0, "transfer_account_id": ids_out["chk"]},
            {"category": "taxes", "amount": -500.0},
        ],
        db_path=db_out,
    )
    create_transaction(
        account_id=ids_out["chk"],
        posted_date=ytd_dt1,
        tx_type="cash_in",
        payee="Bonus",
        amount=500.0,
        category="other_inflow",
        db_path=db_out,
    )
    create_transaction(
        account_id=ids_out["tax"],
        posted_date=ytd_dt1,
        tx_type="transfer",
        payee="Taxable to Roth",
        amount=-500.0,
        category="transfer",
        transfer_account_id=ids_out["roth"],
        db_path=db_out,
    )

    # Verify negative mirror rows in DB A carry exact retirement categories (and 'transfer' for regular transfer leg)
    trad_mirrors = [
        t for t in list_transactions(account_id=ids_in["trad"], db_path=db_in) if t["tx_type"] == "transfer"
    ]
    assert sorted((round(float(t["amount"]), 2), t["category"]) for t in trad_mirrors) == [
        (-10_000.0, "roth_conversion"),
        (-5_000.0, "rmd"),
        (-1_000.0, "sepp_distribution"),
    ]
    ben_mirrors = [
        t for t in list_transactions(account_id=ids_in["ben"], db_path=db_in) if t["tx_type"] == "transfer"
    ]
    assert [(round(float(t["amount"]), 2), t["category"]) for t in ben_mirrors] == [(-2_000.0, "rmd")]
    tax_mirrors = [
        t for t in list_transactions(account_id=ids_in["tax"], db_path=db_in) if t["tx_type"] == "transfer"
    ]
    assert [(round(float(t["amount"]), 2), t["category"]) for t in tax_mirrors] == [(-500.0, "transfer")]

    tel_in = compute_register_cash_flow_telemetry(reference_date=ytd_dt2, db_path=db_in)
    tel_out = compute_register_cash_flow_telemetry(reference_date=ytd_dt2, db_path=db_out)

    for key in (
        "person_1_rmd_withdrawn_ytd",
        "roth_converted_ytd",
        "person_1_roth_converted_ytd",
        "sepp_withdrawn_ytd",
        "person_1_sepp_withdrawn_ytd",
    ):
        assert tel_in[key] == pytest.approx(tel_out[key], abs=0.01), f"Mismatch on {key}"
    assert tel_in["person_1_rmd_withdrawn_ytd"] == pytest.approx(5_000.0)
    assert tel_in["beneficiary_rmd_withdrawn_ytd"] == pytest.approx(2_000.0)
    assert tel_in["rmd_withdrawn_ytd"] == pytest.approx(7_000.0)
    # Outbound Ben RMD split includes a -$500 IRA source tax withholding leg (`$2,000 + $500 = $2,500` gross RMD)
    assert tel_out["beneficiary_rmd_withdrawn_ytd"] == pytest.approx(2_500.0)
    assert tel_out["rmd_withdrawn_ytd"] == pytest.approx(7_500.0)
    assert tel_in["roth_converted_ytd"] == pytest.approx(10_000.0)
    assert tel_in["sepp_withdrawn_ytd"] == pytest.approx(1_000.0)

    bkt_in = compute_portfolio_buckets(as_of_date=ytd_dt2, db_path=db_in)
    bkt_out = compute_portfolio_buckets(as_of_date=ytd_dt2, db_path=db_out)
    assert bkt_in[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL] == pytest.approx(
        bkt_out[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL], abs=0.01
    )
    assert bkt_in["beneficiary_accounts"][0]["ytd_rmd_withdrawn"] == pytest.approx(2_000.0)
    assert bkt_out["beneficiary_accounts"][0]["ytd_rmd_withdrawn"] == pytest.approx(2_500.0)

    # Also test prior_year_end_bal fallback when NO prior-year row exists (only current-year rows)
    db_fb_in = tmp_path / "fallback_in.db"
    db_fb_out = tmp_path / "fallback_out.db"
    init_database(db_path=db_fb_in)
    init_database(db_path=db_fb_out)
    for fb_db in (db_fb_in, db_fb_out):
        update_user_profile(
            {"birth_year": cur_yr - 74, "retirement_age": 65, "is_retired": True},
            db_path=fb_db,
        )
    fb_chk_in = create_account("Checking", "checking", owner="person_1", db_path=db_fb_in)
    fb_trad_in = create_account("Trad IRA", "traditional", owner="person_1", db_path=db_fb_in)
    fb_chk_out = create_account("Checking", "checking", owner="person_1", db_path=db_fb_out)
    fb_trad_out = create_account("Trad IRA", "traditional", owner="person_1", db_path=db_fb_out)
    for aid, db_t in ((fb_trad_in["id"], db_fb_in), (fb_trad_out["id"], db_fb_out)):
        create_transaction(
            account_id=aid,
            posted_date=ytd_dt1,
            tx_type="opening_cash",
            payee="YTD Anchor",
            amount=200_000.0,
            db_path=db_t,
        )
    create_transaction(
        account_id=fb_chk_in["id"],
        posted_date=ytd_dt1,
        tx_type="cash_in",
        payee="Inbound RMD",
        amount=4_000.0,
        splits=[
            {"category": "rmd", "amount": 3_000.0, "transfer_account_id": fb_trad_in["id"]},
            {"category": "sepp_distribution", "amount": 500.0, "transfer_account_id": fb_trad_in["id"]},
            {"category": "other_inflow", "amount": 500.0},
        ],
        db_path=db_fb_in,
    )
    create_transaction(
        account_id=fb_trad_out["id"],
        posted_date=ytd_dt1,
        tx_type="cash_out",
        payee="Outbound RMD",
        amount=-3_500.0,
        splits=[
            {"category": "rmd", "amount": -3_000.0, "transfer_account_id": fb_chk_out["id"]},
            {"category": "sepp_distribution", "amount": -500.0, "transfer_account_id": fb_chk_out["id"]},
        ],
        db_path=db_fb_out,
    )
    fb_bkt_in = compute_portfolio_buckets(as_of_date=ytd_dt2, db_path=db_fb_in)
    fb_bkt_out = compute_portfolio_buckets(as_of_date=ytd_dt2, db_path=db_fb_out)
    assert fb_bkt_in[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL] == pytest.approx(200_000.0)
    assert fb_bkt_in[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL] == pytest.approx(
        fb_bkt_out[DecumulationKeys.PRIOR_YEAR_END_PERSON_1_TRAD_BAL], abs=0.01
    )

    # Also test prior_year_end_bal fallback when no prior-year row exists on Beneficiaries & Trad
    # AND verify restore_transaction preserves mirror retirement categories
    dl_chk = import_statement_transaction(
        account_id=ids_in["chk"],
        posted_date=ytd_dt1,
        amount=8_500.0,
        payee="BANK SPLIT DEPOSIT",
        external_id="dl-split-dep-1",
        db_path=db_in,
    )
    reconcile_account(
        account_id=ids_in["chk"],
        window_start=ytd_dt1,
        window_end=ytd_dt2,
        pair_overrides=[{"downloaded_tx_id": dl_chk["id"], "user_tx_id": in_rmd_tx["id"]}],
        db_path=db_in,
    )
    tel_after_rec = compute_register_cash_flow_telemetry(reference_date=ytd_dt2, db_path=db_in)
    assert tel_after_rec["person_1_rmd_withdrawn_ytd"] == pytest.approx(5_000.0)
    assert tel_after_rec["rmd_withdrawn_ytd"] == pytest.approx(7_000.0)
    assert tel_after_rec["beneficiary_rmd_withdrawn_ytd"] == pytest.approx(2_000.0)
    assert tel_after_rec["sepp_withdrawn_ytd"] == pytest.approx(1_000.0)

    restore_transaction(in_rmd_tx["id"], db_path=db_in)
    # Restored split mirrors must preserve retirement categories (`rmd`, `sepp_distribution`) on IRA legs,
    # while unwound split rows on `dl_chk` must clear retirement categories so telemetry does NOT double-count!
    restored_parent = _get_tx(in_rmd_tx["id"], db_path=db_in)
    assert restored_parent["reconcile_status"] == "active"
    restored_trad_m = _get_tx(restored_parent["splits"][0]["transfer_tx_id"], db_path=db_in)
    restored_ben_m = _get_tx(restored_parent["splits"][1]["transfer_tx_id"], db_path=db_in)
    restored_sepp_m = _get_tx(restored_parent["splits"][2]["transfer_tx_id"], db_path=db_in)
    assert restored_trad_m["category"] == "rmd"
    assert restored_ben_m["category"] == "rmd"
    assert restored_sepp_m["category"] == "sepp_distribution"

    dl_chk_after = _get_tx(dl_chk["id"], db_path=db_in)
    assert all(
        sp["transfer_tx_id"] is None
        and sp["transfer_account_id"] is None
        and sp["category"] == "other_inflow"
        for sp in dl_chk_after["splits"]
    )
    tel_after_restore = compute_register_cash_flow_telemetry(reference_date=ytd_dt2, db_path=db_in)
    for key in (
        "rmd_withdrawn_ytd",
        "person_1_rmd_withdrawn_ytd",
        "beneficiary_rmd_withdrawn_ytd",
        "roth_converted_ytd",
        "person_1_roth_converted_ytd",
        "sepp_withdrawn_ytd",
        "person_1_sepp_withdrawn_ytd",
    ):
        assert tel_after_restore[key] == pytest.approx(tel_in[key], abs=0.01), (
            f"Post-restore telemetry mismatch on {key}"
        )
    bkt_after_restore = compute_portfolio_buckets(as_of_date=ytd_dt2, db_path=db_in)
    assert bkt_after_restore["beneficiary_accounts"][0]["ytd_rmd_withdrawn"] == pytest.approx(2_000.0)

    # Also verify 1-to-1 `restore_transaction` clears retirement categories on `superseded_by_tx_id`
    db_1to1 = tmp_path / "restore_1to1_rmd.db"
    init_database(db_path=db_1to1)
    ids_1to1 = _seed_pair_check_and_iras(db_1to1, cur_yr, prior_dec31)
    u_1to1 = create_transaction(
        account_id=ids_1to1["chk"],
        posted_date=ytd_dt1,
        tx_type="transfer",
        payee="1-to-1 Inbound RMD",
        amount=3_000.0,
        category="rmd",
        transfer_account_id=ids_1to1["trad"],
        db_path=db_1to1,
    )
    d_1to1 = import_statement_transaction(
        account_id=ids_1to1["chk"],
        posted_date=ytd_dt1,
        amount=3_000.0,
        payee="IRA RMD DEPOSIT",
        external_id="dl-1to1-rmd-1",
        db_path=db_1to1,
    )
    reconcile_account(
        account_id=ids_1to1["chk"],
        window_start=ytd_dt1,
        window_end=ytd_dt2,
        pair_overrides=[{"downloaded_tx_id": d_1to1["id"], "user_tx_id": u_1to1["id"]}],
        db_path=db_1to1,
    )
    restore_transaction(u_1to1["id"], db_path=db_1to1)
    d_1to1_after = _get_tx(d_1to1["id"], db_path=db_1to1)
    assert d_1to1_after["tx_type"] == "cash_in"
    assert d_1to1_after["category"] == "other_inflow"
    assert d_1to1_after["transfer_account_id"] is None
    assert d_1to1_after["transfer_tx_id"] is None
    tel_1to1 = compute_register_cash_flow_telemetry(reference_date=ytd_dt2, db_path=db_1to1)
    assert tel_1to1["person_1_rmd_withdrawn_ytd"] == pytest.approx(3_000.0)
    assert tel_1to1["rmd_withdrawn_ytd"] == pytest.approx(3_000.0)


# ---------------------------------------------------------------------------
# P0-02 & P1-01: Bi-Directional Transfer Pairing, Fingerprint Pre-Check & Mirror Guard
# ---------------------------------------------------------------------------


def test_p0_02_strict_bidirectional_transfer_pairing_create_and_update(api_client: TestClient, empty_db_path: Path):
    """P0-02: Enforces strict bi-directional pairing between `tx_type == 'transfer'` and `transfer_account_id`."""
    _, _, dt1, _ = _ytd_safe_dates()
    a1 = create_account("Checking A", "checking", db_path=empty_db_path)
    a2 = create_account("Savings B", "savings", db_path=empty_db_path)

    # 1. Create rejects non-transfer tx_type with transfer_account_id, and non-split transfer without transfer_account_id
    for bad_type in ("cash_out", "cash_in", "opening_cash", "balance_adjustment"):
        resp = api_client.post(
            "/api/transactions",
            json={
                "account_id": a1["id"],
                "posted_date": dt1,
                "tx_type": bad_type,
                "payee": "Invalid Pairing",
                "amount": -100.0,
                "transfer_account_id": a2["id"],
            },
        )
        assert resp.status_code == 400

    resp_missing_cp = api_client.post(
        "/api/transactions",
        json={
            "account_id": a1["id"],
            "posted_date": dt1,
            "tx_type": "transfer",
            "payee": "Missing Counterpart",
            "amount": -100.0,
            "transfer_account_id": None,
        },
    )
    assert resp_missing_cp.status_code == 400

    # 2. Patching a paired transfer to explicit non-transfer `tx_type='cash_out'` clears pairing & deletes mirror
    xfer = create_transaction(
        account_id=a1["id"],
        posted_date=dt1,
        tx_type="transfer",
        payee="Paired Xfer",
        amount=-250.0,
        transfer_account_id=a2["id"],
        db_path=empty_db_path,
    )
    assert xfer["transfer_tx_id"] is not None
    mirror_id = int(xfer["transfer_tx_id"])

    patch_demote = api_client.patch(
        f"/api/transactions/{xfer['id']}",
        json={"tx_type": "cash_out", "expected_version": xfer["version"]},
    )
    assert patch_demote.status_code == 200
    demoted = patch_demote.json()
    assert demoted["tx_type"] == "cash_out"
    assert demoted["category"] == "essential"
    assert demoted["transfer_account_id"] is None
    assert demoted["transfer_tx_id"] is None
    assert _get_tx(mirror_id, db_path=empty_db_path) is None

    # Positive transfer demoted via explicit `tx_type='cash_in'` resets `'transfer'` -> `'other_inflow'`
    xfer_in = create_transaction(
        account_id=a1["id"],
        posted_date=dt1,
        tx_type="transfer",
        payee="Paired Inflow Xfer",
        amount=175.0,
        transfer_account_id=a2["id"],
        db_path=empty_db_path,
    )
    patch_demote_in = api_client.patch(
        f"/api/transactions/{xfer_in['id']}",
        json={"tx_type": "cash_in", "expected_version": xfer_in["version"]},
    )
    assert patch_demote_in.status_code == 200
    demoted_in = patch_demote_in.json()
    assert demoted_in["tx_type"] == "cash_in"
    assert demoted_in["category"] == "other_inflow"
    assert demoted_in["transfer_account_id"] is None
    assert demoted_in["transfer_tx_id"] is None

    # 3. Patching a `cash_out` with `{"transfer_account_id": a2["id"]}` (omitting tx_type) promotes to transfer + mirror
    patch_promote = api_client.patch(
        f"/api/transactions/{demoted['id']}",
        json={"transfer_account_id": a2["id"], "expected_version": demoted["version"]},
    )
    assert patch_promote.status_code == 200
    promoted = patch_promote.json()
    assert promoted["tx_type"] == "transfer"
    assert promoted["category"] == "transfer"
    assert promoted["transfer_account_id"] == a2["id"]
    assert promoted["transfer_tx_id"] is not None
    new_mirror = _get_tx(promoted["transfer_tx_id"], db_path=empty_db_path)
    assert new_mirror is not None
    assert new_mirror["transfer_tx_id"] == promoted["id"]

    # 4. Patching a paired transfer with `{"transfer_account_id": None}` (omitting tx_type) demotes & clears `'transfer'`
    patch_clear_cp = api_client.patch(
        f"/api/transactions/{promoted['id']}",
        json={"transfer_account_id": None, "expected_version": promoted["version"]},
    )
    assert patch_clear_cp.status_code == 200
    cleared = patch_clear_cp.json()
    assert cleared["tx_type"] == "cash_out"
    assert cleared["category"] != "transfer"
    assert cleared["transfer_account_id"] is None
    assert cleared["transfer_tx_id"] is None

    # 5. Direct invariant check: zero half-linked transfers in SQLite
    with get_db_connection(db_path=empty_db_path, write=False) as conn:
        half_linked = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE transfer_account_id IS NOT NULL AND transfer_tx_id IS NULL"
        ).fetchone()[0]
        assert half_linked == 0


def test_p1_01_update_transaction_fingerprint_precheck_and_split_mirror_guard(
    api_client: TestClient, empty_db_path: Path
):
    """
    P1-01:
    1) Fingerprint collision in `update_transaction` raises `ValueError` / `HTTP 400` BEFORE deleting mirrors/splits.
    2) Split mirror `is_split_mirror_leg` guard rejects changing/clearing `transfer_account_id` while allowing idempotent match.
    """
    _, _, dt1, dt2 = _ytd_safe_dates()
    a1 = create_account("Primary Checking", "checking", db_path=empty_db_path)
    a2 = create_account("Target Savings", "savings", db_path=empty_db_path)
    a3 = create_account("Third Account", "savings", db_path=empty_db_path)

    existing = create_transaction(
        account_id=a1["id"],
        posted_date=dt1,
        tx_type="cash_out",
        payee="Collision Target",
        amount=-100.0,
        category="dining",
        db_path=empty_db_path,
    )
    xfer = create_transaction(
        account_id=a1["id"],
        posted_date=dt2,
        tx_type="transfer",
        payee="Collision Target",
        amount=-100.0,
        transfer_account_id=a2["id"],
        db_path=empty_db_path,
    )
    mirror_id = int(xfer["transfer_tx_id"])

    # Attempt to patch `xfer` into the exact fingerprint of `existing`
    resp_fp = api_client.patch(
        f"/api/transactions/{xfer['id']}",
        json={
            "posted_date": dt1,
            "tx_type": "cash_out",
            "category": "dining",
            "expected_version": xfer["version"],
        },
    )
    assert resp_fp.status_code == 400
    assert "Duplicate" in resp_fp.json()["detail"]
    # Verify mirror was NOT deleted prior to collision check!
    assert _get_tx(mirror_id, db_path=empty_db_path) is not None
    assert _get_tx(xfer["id"], db_path=empty_db_path)["transfer_tx_id"] == mirror_id
    assert _get_tx(existing["id"], db_path=empty_db_path) is not None

    # Split mirror leg guard on `transfer_account_id`
    parent_split = create_transaction(
        account_id=a1["id"],
        posted_date=dt2,
        tx_type="cash_out",
        payee="Paycheck Split",
        amount=-500.0,
        splits=[
            {"category": "transfer", "amount": -300.0, "transfer_account_id": a2["id"]},
            {"category": "taxes", "amount": -200.0},
        ],
        db_path=empty_db_path,
    )
    sp_mirror_id = int(parent_split["splits"][0]["transfer_tx_id"])
    sp_mirror = _get_tx(sp_mirror_id, db_path=empty_db_path)

    for bad_cp in (a3["id"], None):
        resp_m = api_client.patch(
            f"/api/transactions/{sp_mirror_id}",
            json={"transfer_account_id": bad_cp, "expected_version": sp_mirror["version"]},
        )
        assert resp_m.status_code == 400
        assert "split transfer mirror" in resp_m.json()["detail"]

    # Idempotent same transfer_account_id succeeds
    resp_ok = api_client.patch(
        f"/api/transactions/{sp_mirror_id}",
        json={"transfer_account_id": a1["id"], "memo": "Safe memo", "expected_version": sp_mirror["version"]},
    )
    assert resp_ok.status_code == 200


def test_p1_01_update_transaction_mirror_fingerprint_collision_returns_400_atomically(
    api_client: TestClient, empty_db_path: Path
):
    """
    P1-01 (mirror collision guard):
    1-to-1 and split mirror `fingerprint` collisions in `update_transaction` return `HTTP 400`
    (`ValueError`) atomically before deleting or mutating any parent, split, or mirror row.
    """
    _, _, dt1, dt2 = _ytd_safe_dates()
    a1 = create_account("Checking 1", "checking", db_path=empty_db_path)
    a2 = create_account("Checking 2", "checking", db_path=empty_db_path)
    a3 = create_account("Checking 3", "checking", db_path=empty_db_path)

    # Pre-existing colliding transfer in a2 (`external_id=NULL`, date=dt2, payee='Beta', amount=+250.0)
    colliding = create_transaction(
        account_id=a2["id"],
        posted_date=dt2,
        tx_type="transfer",
        payee="Beta",
        amount=250.0,
        transfer_account_id=a3["id"],
        db_path=empty_db_path,
    )
    # 1. 1-to-1 transfer (`a1 -> a2`) with legacy NULL external_id on mirror
    t1 = create_transaction(
        account_id=a1["id"],
        posted_date=dt1,
        tx_type="transfer",
        payee="Alpha",
        amount=-250.0,
        transfer_account_id=a2["id"],
        db_path=empty_db_path,
    )
    t1_m_id = int(t1["transfer_tx_id"])

    # 2. Split parent in `a1` whose mirror in `a2` also has legacy NULL external_id
    sp = create_transaction(
        account_id=a1["id"],
        posted_date=dt1,
        tx_type="cash_out",
        payee="Split Alpha",
        amount=-400.0,
        splits=[
            {"category": "transfer", "amount": -250.0, "transfer_account_id": a2["id"]},
            {"category": "taxes", "amount": -150.0},
        ],
        db_path=empty_db_path,
    )
    sp_m_id = int(sp["splits"][0]["transfer_tx_id"])

    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        for row_id in (colliding["id"], t1_m_id, sp_m_id):
            row = conn.execute("SELECT * FROM transactions WHERE id = ?", (int(row_id),)).fetchone()
            new_fp = db_mod.compute_transaction_fingerprint(
                account_id=int(row["account_id"]),
                posted_date=str(row["posted_date"])[:10],
                amount=float(row["amount"]),
                payee=str(row["payee"]),
                external_id=None,
                tx_type=str(row["tx_type"]),
            )
            conn.execute(
                "UPDATE transactions SET external_id = NULL, fingerprint = ? WHERE id = ?",
                (new_fp, int(row_id)),
            )

    t1_before = _get_tx(t1["id"], db_path=empty_db_path)
    t1_m_before = _get_tx(t1_m_id, db_path=empty_db_path)
    r_1to1_clash = api_client.patch(
        f"/api/transactions/{t1['id']}",
        json={"posted_date": dt2, "payee": "Beta", "expected_version": t1_before["version"]},
    )
    assert r_1to1_clash.status_code == 400
    assert "Duplicate" in r_1to1_clash.json()["detail"]
    assert _get_tx(t1["id"], db_path=empty_db_path)["payee"] == "Alpha"
    assert _get_tx(t1_m_id, db_path=empty_db_path)["posted_date"] == t1_m_before["posted_date"]

    sp_before = _get_tx(sp["id"], db_path=empty_db_path)
    sp_m_before = _get_tx(sp_m_id, db_path=empty_db_path)
    r_sp_clash = api_client.patch(
        f"/api/transactions/{sp['id']}",
        json={"posted_date": dt2, "payee": "Beta", "expected_version": sp_before["version"]},
    )
    assert r_sp_clash.status_code == 400
    assert "Duplicate" in r_sp_clash.json()["detail"]
    assert _get_tx(sp["id"], db_path=empty_db_path)["payee"] == "Split Alpha"
    assert _get_tx(sp_m_id, db_path=empty_db_path)["posted_date"] == sp_m_before["posted_date"]


# ---------------------------------------------------------------------------
# P1-02: `accounts.apy_yield` [0.0, 1.0] Bounds & Legacy Import Normalization
# ---------------------------------------------------------------------------


def test_p1_02_apy_yield_decimal_bounds_and_legacy_normalization(
    api_client: TestClient, empty_db_path: Path
):
    """P1-02: Enforces `[0.0, 1.0]` decimal `apy_yield` on API/DB writes while normalizing legacy backups/MD."""
    for bad_apy in (-0.01, 1.01, 4.25, 22.9, 100.0):
        r_post = api_client.post(
            "/api/accounts",
            json={"name": "Bad APY", "account_type": "savings", "apy_yield": bad_apy},
        )
        assert r_post.status_code == 422

        r_qs = api_client.post(
            "/api/onboarding/quick-start-accounts",
            json={
                "accounts": [
                    {"name": "Bad QS", "account_type": "savings", "apy_yield": bad_apy, "cash_balance": 1000.0}
                ]
            },
        )
        assert r_qs.status_code == 422

        with pytest.raises(ValueError, match="apy_yield"):
            create_account("Bad DB APY", "savings", apy_yield=bad_apy, db_path=empty_db_path)

        with pytest.raises(ValueError, match="apy_yield"):
            create_quick_start_accounts_batch(
                [{"name": "Bad QS DB", "account_type": "savings", "apy_yield": bad_apy}],
                db_path=empty_db_path,
            )

    # Valid decimal APR/APY succeeds and `/api/dashboard` liability engine computes cleanly
    cc_resp = api_client.post(
        "/api/accounts",
        json={"name": "Visa Card", "account_type": "credit_card", "apy_yield": 0.229},
    )
    assert cc_resp.status_code == 200
    cc = cc_resp.json()
    assert cc["apy_yield"] == pytest.approx(0.229)

    assert (
        api_client.patch(
            f"/api/accounts/{cc['id']}",
            json={"apy_yield": 4.25, "expected_version": cc["version"]},
        ).status_code
        == 422
    )
    with pytest.raises(ValueError, match="apy_yield"):
        update_account(cc["id"], {"apy_yield": -0.5}, db_path=empty_db_path)

    _, _, dt1, _ = _ytd_safe_dates()
    create_transaction(
        account_id=cc["id"],
        posted_date=dt1,
        tx_type="opening_cash",
        payee="Card Bal",
        amount=-2_500.0,
        db_path=empty_db_path,
    )
    dash_resp = api_client.get("/api/dashboard")
    assert dash_resp.status_code == 200

    # Backup JSON enforces strict [0.0, 1.0] decimal apy_yield; Moneydance converts apr percentage -> decimal
    base_bk = export_backup_dict(db_path=empty_db_path)
    for invalid_bk_apy in (-0.01, 1.01, 4.25):
        bad_bk = json.loads(json.dumps(base_bk))
        bad_bk["tables"]["accounts"].append(
            {"id": 999, "name": "Bad APY Backup", "account_type": "savings", "apy_yield": invalid_bk_apy}
        )
        with pytest.raises(ValueError, match="apy_yield"):
            import_backup_dict(bad_bk, import_mode="replace", db_path=empty_db_path)
        with pytest.raises(ValueError, match="apy_yield"):
            import_backup_dict(bad_bk, import_mode="merge", db_path=empty_db_path)

    valid_bk = json.loads(json.dumps(base_bk))
    valid_bk["tables"]["accounts"].append(
        {"id": 999, "name": "Decimal 4.25 Pct", "account_type": "savings", "apy_yield": 0.0425}
    )
    import_backup_dict(valid_bk, import_mode="replace", db_path=empty_db_path)
    restored = {a["name"]: a for a in list_accounts(db_path=empty_db_path)}
    assert restored["Decimal 4.25 Pct"]["apy_yield"] == pytest.approx(0.0425)

    md_raw = {
        "all_items": [
            {"obj_type": "curr", "id": "USD", "currid": "USD", "type": "c", "dec": "2", "isbase": "y", "rrate": "1.0"},
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {"obj_type": "acct", "id": "b1", "type": "b", "parentid": "root", "name": "MD HYSA", "currid": "USD", "sbal": "0", "apr": "4.25"},
            {"obj_type": "acct", "id": "b2", "type": "b", "parentid": "root", "name": "MD Dec", "currid": "USD", "sbal": "0", "apr": "0.035"},
        ]
    }
    md_bk = convert_moneydance_to_backup_dict(md_raw)
    md_accts = {a["name"]: a for a in md_bk["tables"]["accounts"]}
    assert md_accts["MD HYSA"]["apy_yield"] == pytest.approx(0.0425)
    assert md_accts["MD Dec"]["apy_yield"] == pytest.approx(0.00035)


# ---------------------------------------------------------------------------
# P1-03: `delete_account` CapEx Conversion & Split Parent Version Bump
# ---------------------------------------------------------------------------


def test_p1_03_delete_account_converts_linked_capex_and_bumps_split_parent_version(empty_db_path: Path):
    """P1-03: `delete_account` converts orphaned `register_linked` CapEx to `pre_existing_asset` & bumps split parents."""
    cur_yr, _, dt1, _ = _ytd_safe_dates()
    chk = create_account("Checking", "checking", db_path=empty_db_path)
    sav = create_account("Target Savings", "savings", db_path=empty_db_path)

    capex_tx = create_transaction(
        account_id=sav["id"],
        posted_date=dt1,
        tx_type="cash_out",
        payee="Roof Replacement",
        amount=-18_000.0,
        category="capex",
        db_path=empty_db_path,
    )
    cx = create_capex_item(
        name="Roof",
        origin_type="register_linked",
        cost=18_000.0,
        start_year=cur_yr,
        recurrence_years=20,
        linked_transaction_id=capex_tx["id"],
        db_path=empty_db_path,
    )
    assert cx["version"] == 1

    split_parent = create_transaction(
        account_id=chk["id"],
        posted_date=dt1,
        tx_type="cash_out",
        payee="Paycheck With Savings Leg",
        amount=-1_000.0,
        splits=[
            {"category": "transfer", "amount": -400.0, "transfer_account_id": sav["id"]},
            {"category": "taxes", "amount": -600.0},
        ],
        db_path=empty_db_path,
    )
    orig_parent_ver = int(split_parent["version"])

    assert delete_account(sav["id"], expected_version=sav["version"], db_path=empty_db_path) is True

    after_cx = next(it for it in list_capex_items(db_path=empty_db_path) if it["id"] == cx["id"])
    assert after_cx["origin_type"] == "pre_existing_asset"
    assert after_cx["linked_transaction_id"] is None
    assert after_cx["version"] == 2

    after_parent = _get_tx(split_parent["id"], db_path=empty_db_path)
    assert after_parent is not None
    assert after_parent["version"] == orig_parent_ver + 1
    assert after_parent["splits"][0]["transfer_account_id"] is None
    assert after_parent["splits"][0]["transfer_tx_id"] is None


# ---------------------------------------------------------------------------
# P1-04, P1-05, P2-02: Category Rules & Consolidation Alignment
# ---------------------------------------------------------------------------


def test_p1_04_p1_05_p2_02_category_rules_and_consolidation_alignment(
    api_client: TestClient, empty_db_path: Path
):
    """
    P1-04: `update_category_rule` updates `display_name` when renaming `category_key`.
    P1-05: `delete_category_rule` validates `reassign_to` via `_validate_spending_category_key`.
    P2-02: `apply_category_consolidation` matches `preview_category_consolidation` predicates.
    """
    _, _, dt1, dt2 = _ytd_safe_dates()
    chk = create_account("Checking", "checking", db_path=empty_db_path)
    sav = create_account("Savings", "savings", db_path=empty_db_path)

    # Seed custom rule with custom display_name
    r_create = api_client.post(
        "/api/categories",
        json={"category_key": "Local Coffee", "flow_group": "discretionary"},
    )
    assert r_create.status_code == 200
    rule_ver = r_create.json()["version"]

    # P1-04: rename plain -> colon key and then plain -> plain
    r_ren1 = api_client.patch(
        "/api/categories/local_coffee",
        json={"new_category_key": "Travel:Espresso", "expected_version": rule_ver},
    )
    assert r_ren1.status_code == 200
    renamed1 = r_ren1.json()
    assert renamed1["display_name"] == "Travel:Espresso"
    assert format_category_display_label(renamed1["category_key"], renamed1["display_name"]) == "Travel:Espresso"

    r_ren2 = api_client.patch(
        f"/api/categories/{renamed1['category_key']}",
        json={"new_category_key": "artisan_bakery", "expected_version": renamed1["version"]},
    )
    assert r_ren2.status_code == 200
    renamed2 = r_ren2.json()
    assert renamed2["display_name"] == ""
    assert format_category_display_label(renamed2["category_key"], renamed2["display_name"]) == "Artisan Bakery"

    # P1-05: `delete_category_rule` rejects system or income categories as `reassign_to` for a spending category
    for forbidden_target in ("split", "transfer", "salary", "contribution"):
        resp_del_bad = api_client.delete(
            "/api/categories/artisan_bakery",
            params={"reassign_to": forbidden_target},
        )
        assert resp_del_bad.status_code == 400
        with pytest.raises(ValueError):
            delete_category_rule("artisan_bakery", reassign_to=forbidden_target, db_path=empty_db_path)

    # Valid reassign succeeds
    assert api_client.delete("/api/categories/artisan_bakery", params={"reassign_to": "dining"}).status_code == 200

    # P2-02: Consolidation preview vs. apply exact parity
    src_cat = "coffee_shop_custom"
    active_flat = create_transaction(
        account_id=chk["id"],
        posted_date=dt1,
        tx_type="cash_out",
        payee="Active Coffee",
        amount=-12.0,
        category=src_cat,
        db_path=empty_db_path,
    )
    superseded_flat = create_transaction(
        account_id=chk["id"],
        posted_date=dt1,
        tx_type="cash_out",
        payee="Superseded Coffee",
        amount=-12.0,
        category=src_cat,
        db_path=empty_db_path,
    )
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        conn.execute(
            "UPDATE transactions SET reconcile_status = 'superseded', superseded_by_tx_id = ? WHERE id = ?",
            (active_flat["id"], superseded_flat["id"]),
        )
    split_parent = create_transaction(
        account_id=chk["id"],
        posted_date=dt2,
        tx_type="cash_out",
        payee="Mixed Split",
        amount=-50.0,
        splits=[
            {"category": src_cat, "amount": -20.0},
            {"category": "groceries", "amount": -30.0},
        ],
        db_path=empty_db_path,
    )
    # Non-cash reinvest_div & transfer rows must NEVER be counted or rewritten by consolidation
    div_tx = create_transaction(
        account_id=sav["id"],
        posted_date=dt2,
        tx_type="reinvest_div",
        payee="Div Reinvest",
        amount=10.0,
        ticker="VTI",
        shares_delta=0.1,
        price_per_share=100.0,
        category=src_cat,
        db_path=empty_db_path,
    )

    preview = preview_category_consolidation(db_path=empty_db_path)
    sug = next(s for s in preview["suggestions"] if s["source_key"] == src_cat)
    assert sug["tx_count"] == 2  # 1 active flat + 1 active non-transfer split leg
    assert sug["total_spend"] == pytest.approx(32.0)

    applied = apply_category_consolidation(
        [{"source_key": src_cat, "target_key": "dining"}],
        db_path=empty_db_path,
    )
    assert applied["updated_transactions"] == 1
    assert applied["updated_splits"] == 1
    assert _get_tx(active_flat["id"], db_path=empty_db_path)["category"] == "dining"
    assert _get_tx(superseded_flat["id"], db_path=empty_db_path)["category"] == "dining"
    assert _get_tx(div_tx["id"], db_path=empty_db_path)["category"] == src_cat
    assert _get_tx(split_parent["id"], db_path=empty_db_path)["splits"][0]["category"] == "dining"


# ---------------------------------------------------------------------------
# P1-07 & P1-11: Contribution Categories & Historical `compute_portfolio_buckets`
# ---------------------------------------------------------------------------


def test_p1_07_retirement_contribution_categories_excluded_from_spend_and_counted_in_inflows(
    empty_db_path: Path,
):
    """P1-07: Verifies `contribution` & sibling categories are non-spend and counted as retirement additions."""
    for cat_key in (
        "contribution",
        "nondeductible_ira_contribution",
        "employer_match",
    ):
        assert cat_key in CANONICAL_NON_SPEND_SEED_KEYS

    cur_yr, _, dt1, dt2 = _ytd_safe_dates()
    update_user_profile({"birth_year": cur_yr - 40, "retirement_age": 65, "is_retired": False}, db_path=empty_db_path)
    chk = create_account("Checking", "checking", owner="person_1", db_path=empty_db_path)
    k401 = create_account("401(k)", "traditional", owner="person_1", is_employer_plan=True, db_path=empty_db_path)

    create_transaction(
        account_id=chk["id"],
        posted_date=dt1,
        tx_type="cash_in",
        payee="Employer Paycheck",
        amount=5_000.0,
        category="salary",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=chk["id"],
        posted_date=dt1,
        tx_type="cash_out",
        payee="Direct Deferral",
        amount=-1_000.0,
        category="contribution",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=k401["id"],
        posted_date=dt1,
        tx_type="cash_in",
        payee="401k Payroll Deferral",
        amount=1_250.0,
        category="contribution",
        db_path=empty_db_path,
    )

    tel = compute_register_cash_flow_telemetry(reference_date=dt2, db_path=empty_db_path)
    assert tel["auto_derived_core_spend"] == pytest.approx(0.0)
    assert tel["auto_trad_contrib_12m"] == pytest.approx(1_250.0)
    assert tel["auto_trad_contrib_p1_12m"] == pytest.approx(1_250.0)


def test_p1_11_compute_portfolio_buckets_derives_cur_year_from_as_of_date(empty_db_path: Path):
    """P1-11: `compute_portfolio_buckets(as_of_date=...)` uses `int(today_iso[:4])` rather than wall-clock UTC year."""
    cur_yr = eastern_today().year
    hist_yr = cur_yr - 2
    hist_prior_dec31 = f"{hist_yr - 1}-12-31"
    hist_rmd_date = f"{hist_yr}-04-10"
    hist_as_of = f"{hist_yr}-07-15"
    current_yr_rmd_date = f"{cur_yr}-02-15"

    update_user_profile(
        {"birth_year": hist_yr - 74, "retirement_age": 65, "is_retired": True},
        db_path=empty_db_path,
    )
    ben = create_account(
        name="Inherited IRA",
        account_type="traditional",
        owner="person_1",
        is_inherited=True,
        inherited_rule="ten_year_annual_rmd",
        inherited_death_year=hist_yr - 3,
        inherited_final_year=hist_yr + 7,
        db_path=empty_db_path,
    )
    chk = create_account(name="Checking", account_type="checking", owner="person_1", db_path=empty_db_path)
    create_transaction(
        account_id=ben["id"],
        posted_date=hist_prior_dec31,
        tx_type="opening_cash",
        payee="Prior Year End",
        amount=120_000.0,
        db_path=empty_db_path,
    )
    # RMD in historical target year
    create_transaction(
        account_id=ben["id"],
        posted_date=hist_rmd_date,
        tx_type="transfer",
        payee="Historical RMD",
        amount=-6_500.0,
        category="rmd",
        transfer_account_id=chk["id"],
        db_path=empty_db_path,
    )
    # RMD in current wall-clock year (must be ignored when `as_of_date == hist_as_of`)
    create_transaction(
        account_id=ben["id"],
        posted_date=current_yr_rmd_date,
        tx_type="transfer",
        payee="Current Year RMD",
        amount=-9_000.0,
        category="rmd",
        transfer_account_id=chk["id"],
        db_path=empty_db_path,
    )

    bkt = compute_portfolio_buckets(as_of_date=hist_as_of, db_path=empty_db_path)
    assert len(bkt["beneficiary_accounts"]) == 1
    ben_bkt = bkt["beneficiary_accounts"][0]
    assert ben_bkt["prior_year_end_bal"] == pytest.approx(120_000.0)
    assert ben_bkt["ytd_rmd_withdrawn"] == pytest.approx(6_500.0)


# ---------------------------------------------------------------------------
# P0-03, P2-01, P1-10 + Class Guard 2: Reconcile Basis, As-Of Scoping & Restore Unwinding
# ---------------------------------------------------------------------------


def test_p0_03_p2_01_reconcile_basis_conservation_historical_as_of_and_scoped_quotes(
    empty_db_path: Path,
):
    """
    P0-03 & P2-01 + Class Guard 2:
    1) Non-zero-share `reconcile_account` computes `cost_basis_delta = round(target_basis - curr_basis_total, 2)`
       for both upward and downward basis updates (zero 2x doubling).
    2) `pos_cutoff_iso = effective_as_of` even when `as_of_date` is omitted with historical `window_end`.
    3) `preview_account_reconcile` returns `positions` scoped `<= effective_as_of` with `as_of_date`-scoped EOD quotes.
    4) Dead `get_latest_ticker_prices` is deleted from `ebenezer.database`.
    """
    assert not hasattr(db_mod, "get_latest_ticker_prices")

    today = eastern_today()
    d_early = (today - timedelta(days=30)).isoformat()
    d_cutoff = (today - timedelta(days=15)).isoformat()
    d_recent = (today - timedelta(days=2)).isoformat()

    # Seed custom ticker `B2BTST` with distinct historical vs recent EOD quotes + archive_spot noise
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, source) VALUES (?, ?, ?, ?, ?, ?)",
            ("B2BTST", d_early, 100.0, 100.0, 100.0, "eod"),
        )
        conn.execute(
            "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, source) VALUES (?, ?, ?, ?, ?, ?)",
            ("B2BTST", d_cutoff, 120.0, 120.0, 120.0, "eod"),
        )
        conn.execute(
            "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, source) VALUES (?, ?, ?, ?, ?, ?)",
            ("B2BTST", d_recent, 250.0, 250.0, 250.0, "eod"),
        )
        conn.execute(
            "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, source) VALUES (?, ?, ?, ?, ?, ?)",
            ("B2BTST", d_cutoff, 120.0, 120.0, 120.0, "eod"),
        )
        # Newer archive_spot bar after d_cutoff should be ignored by as_of_date=d_cutoff
        conn.execute(
            "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, source) VALUES (?, ?, ?, ?, ?, ?)",
            ("B2BTST", (today - timedelta(days=1)).isoformat(), 999.0, 999.0, 999.0, "archive_spot"),
        )

    px_hist = get_latest_and_prev_ticker_prices(tickers=["B2BTST"], as_of_date=d_cutoff, db_path=empty_db_path)
    assert px_hist["B2BTST"]["last_price"] == pytest.approx(120.0)
    assert px_hist["B2BTST"]["as_of_date"] == d_cutoff

    acct = create_account("Taxable", "taxable", db_path=empty_db_path)
    create_transaction(
        account_id=acct["id"],
        posted_date=d_early,
        tx_type="cash_in",
        payee="Seed Cash",
        amount=5_000.0,
        category="transfer",
        db_path=empty_db_path,
    )
    create_transaction(
        account_id=acct["id"],
        posted_date=d_early,
        tx_type="buy",
        payee="Buy Early",
        ticker="B2BTST",
        shares_delta=10.0,
        price_per_share=100.0,
        amount=-1_000.0,
        db_path=empty_db_path,
    )
    # Later buy AFTER d_cutoff
    create_transaction(
        account_id=acct["id"],
        posted_date=d_recent,
        tx_type="buy",
        payee="Buy Recent",
        ticker="B2BTST",
        shares_delta=5.0,
        price_per_share=250.0,
        amount=-1_250.0,
        db_path=empty_db_path,
    )

    # Preview at `d_cutoff` sees ONLY 10 shares, $1,000 basis, and $120 price (ignoring recent +5 shares and $250 price)
    prev = preview_account_reconcile(account_id=acct["id"], as_of_date=d_cutoff, db_path=empty_db_path)
    assert prev["effective_as_of"] == d_cutoff
    assert len(prev["positions"]) == 1
    assert prev["positions"][0]["ticker"] == "B2BTST"
    assert prev["positions"][0]["shares"] == pytest.approx(10.0)
    assert prev["positions"][0]["cost_basis_total"] == pytest.approx(1_000.0)
    assert prev["positions"][0]["latest_price"] == pytest.approx(120.0)
    assert prev["positions"][0]["latest_price_date"] == d_cutoff

    # Reconcile at historical `window_end=d_cutoff` with `as_of_date=None` -> `pos_cutoff_iso = effective_as_of = d_cutoff`
    # (`window_start` after `d_early` keeps the settled early buy active rather than superseding it.)
    # Target 15 shares with total basis $1,600 -> `cost_basis_delta = 1600 - 1000 = 600` (not 1600!), shares_delta = +5 at d_cutoff!
    d_win_start = (today - timedelta(days=20)).isoformat()
    rec_up = reconcile_account(
        account_id=acct["id"],
        window_start=d_win_start,
        window_end=d_cutoff,
        as_of_date=None,
        use_opening_date=False,
        target_positions=[{"ticker": "B2BTST", "target_shares": 15.0, "cost_basis_total": 1_600.0}],
        db_path=empty_db_path,
    )
    adj_txs = [t for t in list_transactions(account_id=acct["id"], db_path=empty_db_path) if t["tx_type"] == "shares_in"]
    assert len(adj_txs) == 1
    assert adj_txs[0]["posted_date"] == d_cutoff
    assert adj_txs[0]["shares_delta"] == pytest.approx(5.0)
    assert adj_txs[0]["cost_basis_delta"] == pytest.approx(600.0)
    assert rec_up["account_id"] == acct["id"]

    # Check ledger as of `d_cutoff`: shares == 15.0 and cost_basis_total == 1600.0 (zero 2x doubling)
    led_cutoff = compute_account_ledgers(as_of_date=d_cutoff, db_path=empty_db_path)["accounts"][0]
    assert led_cutoff["positions"][0]["shares"] == pytest.approx(15.0)
    assert led_cutoff["positions"][0]["cost_basis_total"] == pytest.approx(1_600.0)

    # Downward basis conservation: add 2 shares at `d_cutoff` with statement total basis lowered to $1,400 -> delta = -100.0
    # Verify BOTH `use_opening_date=False` AND `use_opening_date=True` when `curr_shares > 0`!
    for use_open_flag, acct_label in (
        (False, "Taxable Downward Cutoff"),
        (True, "Taxable Downward OpeningTrue"),
    ):
        acct_dn = create_account(acct_label, "taxable", db_path=empty_db_path)
        create_transaction(
            account_id=acct_dn["id"],
            posted_date=d_early,
            tx_type="buy",
            payee="Init Buy",
            ticker="B2BTST",
            shares_delta=10.0,
            price_per_share=150.0,
            amount=-1_500.0,
            db_path=empty_db_path,
        )
        targets = [{"ticker": "B2BTST", "target_shares": 12.0, "cost_basis_total": 1_400.0}]
        if use_open_flag:
            # Also verify a brand-new opening ticker (`curr_shares == 0`) still anchors at `d_early - 1d`
            targets.append({"ticker": "VTI", "target_shares": 5.0, "cost_basis_total": 500.0})
        reconcile_account(
            account_id=acct_dn["id"],
            as_of_date=d_cutoff,
            use_opening_date=use_open_flag,
            target_positions=targets,
            db_path=empty_db_path,
        )
        led_dn = compute_account_ledgers(as_of_date=d_cutoff, db_path=empty_db_path)
        dn_led = next(a for a in led_dn["accounts"] if a["id"] == acct_dn["id"])
        dn_pos = {p["ticker"]: p for p in dn_led["positions"]}
        assert dn_pos["B2BTST"]["shares"] == pytest.approx(12.0)
        assert dn_pos["B2BTST"]["cost_basis_total"] == pytest.approx(1_400.0)
        dn_adj_rows = {
            t["ticker"]: t
            for t in list_transactions(account_id=acct_dn["id"], db_path=empty_db_path)
            if t["tx_type"] == "shares_in"
        }
        assert dn_adj_rows["B2BTST"]["posted_date"] == d_cutoff
        assert dn_adj_rows["B2BTST"]["cost_basis_delta"] == pytest.approx(-100.0)
        if use_open_flag:
            expected_open_dt = (date.fromisoformat(d_early) - timedelta(days=1)).isoformat()
            assert dn_pos["VTI"]["shares"] == pytest.approx(5.0)
            assert dn_pos["VTI"]["cost_basis_total"] == pytest.approx(500.0)
            assert dn_adj_rows["VTI"]["posted_date"] == expected_open_dt


def test_p0_03_reconcile_target_positions_basis_conservation_equal_and_lower_shares(
    empty_db_path: Path,
):
    """
    P0-03 (equal & downward share targets):
    Verifies `reconcile_account(..., target_positions=...)` reconciles `cost_basis_total`
    accurately when `target_shares == curr_shares` (upward, downward, zero-basis) and when
    `target_shares < curr_shares` (lower basis, unchanged basis, higher basis, zero basis,
    omitted `None` proportional relief, and full exit `0` shares).
    """
    today = eastern_today()
    d_buy = (today - timedelta(days=30)).isoformat()
    d_cut = (today - timedelta(days=10)).isoformat()

    def _seed_150_vti(label: str) -> dict[str, int]:
        acct = create_account(label, "taxable", db_path=empty_db_path)
        create_transaction(
            account_id=acct["id"],
            posted_date=d_buy,
            tx_type="shares_in",
            payee="Seed 150 VTI",
            ticker="VTI",
            shares_delta=150.0,
            cost_basis_delta=8_500.0,
            db_path=empty_db_path,
        )
        return acct

    # 1. Equal shares (`150 == 150`) with higher, lower, and `$0.00` target basis
    a_eq_up = _seed_150_vti("Eq Up")
    reconcile_account(
        account_id=a_eq_up["id"],
        as_of_date=d_cut,
        target_positions=[{"ticker": "VTI", "target_shares": 150.0, "cost_basis_total": 9_999.0}],
        db_path=empty_db_path,
    )
    pos_eq_up = compute_account_ledgers(as_of_date=d_cut, db_path=empty_db_path)["accounts_by_id"][a_eq_up["id"]]["positions"][0]
    assert pos_eq_up["shares"] == pytest.approx(150.0)
    assert pos_eq_up["cost_basis_total"] == pytest.approx(9_999.0)

    a_eq_dn = _seed_150_vti("Eq Down")
    reconcile_account(
        account_id=a_eq_dn["id"],
        as_of_date=d_cut,
        target_positions=[{"ticker": "VTI", "target_shares": 150.0, "cost_basis_total": 6_200.0}],
        db_path=empty_db_path,
    )
    pos_eq_dn = compute_account_ledgers(as_of_date=d_cut, db_path=empty_db_path)["accounts_by_id"][a_eq_dn["id"]]["positions"][0]
    assert pos_eq_dn["shares"] == pytest.approx(150.0)
    assert pos_eq_dn["cost_basis_total"] == pytest.approx(6_200.0)

    a_eq_zero = _seed_150_vti("Eq Zero")
    reconcile_account(
        account_id=a_eq_zero["id"],
        as_of_date=d_cut,
        target_positions=[{"ticker": "VTI", "target_shares": 150.0, "cost_basis_total": 0.0}],
        db_path=empty_db_path,
    )
    pos_eq_zero = compute_account_ledgers(as_of_date=d_cut, db_path=empty_db_path)["accounts_by_id"][a_eq_zero["id"]]["positions"][0]
    assert pos_eq_zero["shares"] == pytest.approx(150.0)
    assert pos_eq_zero["cost_basis_total"] == pytest.approx(0.0)

    # 2. Fewer shares (`150 -> 100`) with explicit lower, unchanged, higher, zero, and omitted basis
    for label, tgt_sh, tgt_basis, exp_basis in (
        ("Dn Lower", 100.0, 6_200.0, 6_200.0),
        ("Dn SameBasis", 100.0, 8_500.0, 8_500.0),
        ("Dn Higher", 100.0, 9_000.0, 9_000.0),
        ("Dn Zero", 100.0, 0.0, 0.0),
        ("Dn Proportional", 100.0, None, 5_666.67),
    ):
        a_dn = _seed_150_vti(label)
        reconcile_account(
            account_id=a_dn["id"],
            as_of_date=d_cut,
            target_positions=[{"ticker": "VTI", "target_shares": tgt_sh, "cost_basis_total": tgt_basis}],
            db_path=empty_db_path,
        )
        pos_dn = compute_account_ledgers(as_of_date=d_cut, db_path=empty_db_path)["accounts_by_id"][a_dn["id"]]["positions"][0]
        assert pos_dn["shares"] == pytest.approx(tgt_sh), label
        assert pos_dn["cost_basis_total"] == pytest.approx(exp_basis, abs=0.01), label

    # 3. Full exit (`150 -> 0`) with explicit `cost_basis_total=0.0`
    a_exit = _seed_150_vti("Dn Exit")
    reconcile_account(
        account_id=a_exit["id"],
        as_of_date=d_cut,
        target_positions=[{"ticker": "VTI", "target_shares": 0.0, "cost_basis_total": 0.0}],
        db_path=empty_db_path,
    )
    assert compute_account_ledgers(as_of_date=d_cut, db_path=empty_db_path)["accounts_by_id"][a_exit["id"]]["positions"] == []


def test_p0_03_patch_system_adjustment_preserves_basis_and_rejects_user_zero_share_shares_in(
    api_client: TestClient, empty_db_path: Path
):
    """
    P0-03 (PATCH on `ENTRY_SOURCE_SYSTEM_ADJUSTMENT` rows):
    1) `PATCH /api/transactions/{id}` (`memo` metadata edit) on all 3 `system_adjustment` types
       created by `reconcile_account(..., target_positions=...)` succeeds (`HTTP 200`) and preserves
       `cost_basis_delta` and `cost_basis_total`:
         - Zero-share `shares_in` basis adjustment (`150 == 150`, `$9,999.00`)
         - `shares_out` with negative `cost_basis_delta` (`150 -> 100`, `$6,200.00`, delta `-2,300.00`)
         - `shares_in` with negative `cost_basis_delta` (`150 -> 200`, `$4,000.00`, delta `-4,500.00`)
    2) `PATCH /api/transactions/{id}` on a normal user-entered `shares_in` row setting
       `shares_delta=0.0` still returns `HTTP 400`.
    """
    today = eastern_today()
    d_buy = (today - timedelta(days=30)).isoformat()
    d_cut = (today - timedelta(days=10)).isoformat()

    def _seed_150_vti(label: str) -> tuple[dict, dict]:
        acct = create_account(label, "taxable", db_path=empty_db_path)
        seed_tx = create_transaction(
            account_id=acct["id"],
            posted_date=d_buy,
            tx_type="shares_in",
            payee="Seed 150 VTI",
            ticker="VTI",
            shares_delta=150.0,
            cost_basis_delta=8_500.0,
            db_path=empty_db_path,
        )
        return acct, seed_tx

    # Case 1: Zero-share `shares_in` basis adjustment (150 == 150, $9,999.00)
    a1, seed_tx_1 = _seed_150_vti("SysAdj ZeroShare")
    rec1 = reconcile_account(
        account_id=a1["id"],
        as_of_date=d_cut,
        target_positions=[{"ticker": "VTI", "target_shares": 150.0, "cost_basis_total": 9_999.0}],
        db_path=empty_db_path,
    )
    adj1 = rec1["adjustments_created"][0]
    assert adj1["entry_source"] == "system_adjustment"
    assert adj1["tx_type"] == "shares_in"
    assert adj1["shares_delta"] == pytest.approx(0.0)
    assert adj1["cost_basis_delta"] == pytest.approx(1_499.0)

    r1 = api_client.patch(
        f"/api/transactions/{adj1['id']}",
        json={"memo": "Verified basis", "expected_version": adj1["version"]},
    )
    assert r1.status_code == 200, r1.text
    b1 = r1.json()
    assert b1["memo"] == "Verified basis"
    assert b1["shares_delta"] == pytest.approx(0.0)
    assert b1["cost_basis_delta"] == pytest.approx(1_499.0)
    pos1 = compute_account_ledgers(as_of_date=d_cut, db_path=empty_db_path)["accounts_by_id"][a1["id"]]["positions"][0]
    assert pos1["shares"] == pytest.approx(150.0)
    assert pos1["cost_basis_total"] == pytest.approx(9_999.0)

    # Case 2: `shares_out` with negative `cost_basis_delta` (150 -> 100, $6,200.00 -> delta -2300.0)
    a2, _ = _seed_150_vti("SysAdj SharesOut NegBasis")
    rec2 = reconcile_account(
        account_id=a2["id"],
        as_of_date=d_cut,
        target_positions=[{"ticker": "VTI", "target_shares": 100.0, "cost_basis_total": 6_200.0}],
        db_path=empty_db_path,
    )
    adj2 = rec2["adjustments_created"][0]
    assert adj2["entry_source"] == "system_adjustment"
    assert adj2["tx_type"] == "shares_out"
    assert adj2["shares_delta"] == pytest.approx(-50.0)
    assert adj2["cost_basis_delta"] == pytest.approx(-2_300.0)

    r2 = api_client.patch(
        f"/api/transactions/{adj2['id']}",
        json={"memo": "Verified FIFO sale", "expected_version": adj2["version"]},
    )
    assert r2.status_code == 200, r2.text
    b2 = r2.json()
    assert b2["memo"] == "Verified FIFO sale"
    assert b2["shares_delta"] == pytest.approx(-50.0)
    assert b2["cost_basis_delta"] == pytest.approx(-2_300.0)
    pos2 = compute_account_ledgers(as_of_date=d_cut, db_path=empty_db_path)["accounts_by_id"][a2["id"]]["positions"][0]
    assert pos2["shares"] == pytest.approx(100.0)
    assert pos2["cost_basis_total"] == pytest.approx(6_200.0)

    # Case 3: `shares_in` with negative `cost_basis_delta` (150 -> 200, $4,000.00 -> delta -4500.0)
    a3, _ = _seed_150_vti("SysAdj SharesIn NegBasis")
    rec3 = reconcile_account(
        account_id=a3["id"],
        as_of_date=d_cut,
        target_positions=[{"ticker": "VTI", "target_shares": 200.0, "cost_basis_total": 4_000.0}],
        db_path=empty_db_path,
    )
    adj3 = rec3["adjustments_created"][0]
    assert adj3["entry_source"] == "system_adjustment"
    assert adj3["tx_type"] == "shares_in"
    assert adj3["shares_delta"] == pytest.approx(50.0)
    assert adj3["cost_basis_delta"] == pytest.approx(-4_500.0)

    r3 = api_client.patch(
        f"/api/transactions/{adj3['id']}",
        json={"memo": "Verified transfer in", "expected_version": adj3["version"]},
    )
    assert r3.status_code == 200, r3.text
    b3 = r3.json()
    assert b3["memo"] == "Verified transfer in"
    assert b3["shares_delta"] == pytest.approx(50.0)
    assert b3["cost_basis_delta"] == pytest.approx(-4_500.0)
    pos3 = compute_account_ledgers(as_of_date=d_cut, db_path=empty_db_path)["accounts_by_id"][a3["id"]]["positions"][0]
    assert pos3["shares"] == pytest.approx(200.0)
    assert pos3["cost_basis_total"] == pytest.approx(4_000.0)

    # Case 4: Normal user-entered `shares_in` row setting `shares_delta=0.0` must still return HTTP 400
    assert seed_tx_1["entry_source"] == "user_entered"
    fresh_seed_1 = _get_tx(seed_tx_1["id"], db_path=empty_db_path)
    r_bad_user = api_client.patch(
        f"/api/transactions/{seed_tx_1['id']}",
        json={"shares_delta": 0.0, "expected_version": fresh_seed_1["version"]},
    )
    assert r_bad_user.status_code == 400
    assert "requires shares > 0" in r_bad_user.json()["detail"]
    assert _get_tx(seed_tx_1["id"], db_path=empty_db_path)["shares_delta"] == pytest.approx(150.0)


def test_p1_10_reconcile_preserves_counterpart_unreconciled_and_restore_unwinds_mirrors(
    api_client: TestClient, empty_db_path: Path
):
    """
    P1-10 + Class Guard 2:
    1) Porting split-transfer mirrors during `reconcile_account` does NOT stamp `reconciled=1` on unreconciled counterparts.
    2) Detaches orphaned `d_row.transfer_tx_id` when `u_row` is `is_split == 1`.
    3) `restore_transaction` unwinds ported mirrors (split AND 1-to-1) back to `tx_id` without creating duplicate mirrors.
    """
    _, _, dt1, dt2 = _ytd_safe_dates()
    chk = create_account("Checking", "checking", db_path=empty_db_path)
    sav = create_account("Savings", "savings", db_path=empty_db_path)
    ira = create_account("Trad IRA", "traditional", db_path=empty_db_path)

    # Case A: Split transaction with mirror in `sav`, plus pre-existing downloaded row that wrongly linked to `ira`
    u_split = create_transaction(
        account_id=chk["id"],
        posted_date=dt1,
        tx_type="cash_out",
        payee="Manual Split Transfer",
        amount=-500.0,
        splits=[
            {"category": "transfer", "amount": -300.0, "transfer_account_id": sav["id"]},
            {"category": "groceries", "amount": -200.0},
        ],
        db_path=empty_db_path,
    )
    sav_mirror_id = int(u_split["splits"][0]["transfer_tx_id"])
    assert _get_tx(sav_mirror_id, db_path=empty_db_path)["reconciled"] is False

    d_row = import_statement_transaction(
        account_id=chk["id"],
        posted_date=dt1,
        amount=-500.0,
        payee="BANK DEBIT 500",
        external_id="dl-split-500",
        db_path=empty_db_path,
    )
    # Give d_row a stale 1-to-1 link to `ira` so we verify orphan cleanup
    orphan_cp = create_transaction(
        account_id=ira["id"],
        posted_date=dt1,
        tx_type="cash_in",
        payee="Orphaned CP",
        amount=500.0,
        category="transfer",
        db_path=empty_db_path,
    )
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        conn.execute(
            "UPDATE transactions SET tx_type = 'transfer', transfer_account_id = ?, transfer_tx_id = ? WHERE id = ?",
            (ira["id"], orphan_cp["id"], d_row["id"]),
        )
        conn.execute(
            "UPDATE transactions SET tx_type = 'transfer', transfer_account_id = ?, transfer_tx_id = ? WHERE id = ?",
            (chk["id"], d_row["id"], orphan_cp["id"]),
        )

    reconcile_account(
        account_id=chk["id"],
        window_start=dt1,
        window_end=dt2,
        pair_overrides=[{"downloaded_tx_id": d_row["id"], "user_tx_id": u_split["id"]}],
        db_path=empty_db_path,
    )
    # Counterpart mirror in unreconciled `sav` must still have `reconciled == False`!
    sav_m_after_rec = _get_tx(sav_mirror_id, db_path=empty_db_path)
    assert sav_m_after_rec["reconciled"] is False
    assert sav_m_after_rec["transfer_tx_id"] == d_row["id"]
    # Orphaned counterpart `orphan_cp` was cleanly detached
    orphan_after = _get_tx(orphan_cp["id"], db_path=empty_db_path)
    assert orphan_after["transfer_tx_id"] is None
    assert orphan_after["transfer_account_id"] is None
    assert orphan_after["tx_type"] == "cash_in"

    # Restore superseded split via REST endpoint: must unwind `sav_mirror_id` back to `u_split`, ZERO duplicates in `sav`!
    resp_rest_split = api_client.post(f"/api/transactions/{u_split['id']}/restore")
    assert resp_rest_split.status_code == 200
    sav_txs_after = list_transactions(account_id=sav["id"], db_path=empty_db_path)
    assert [t["id"] for t in sav_txs_after] == [sav_mirror_id]
    assert sav_txs_after[0]["transfer_tx_id"] == u_split["id"]
    d_after_restore = _get_tx(d_row["id"], db_path=empty_db_path)
    assert d_after_restore["splits"] == [] or all(s["transfer_tx_id"] is None for s in d_after_restore["splits"])

    # Case B: 1-to-1 transfer reconcile + restore unwinds without duplicate mirror
    u_one = create_transaction(
        account_id=chk["id"],
        posted_date=dt2,
        tx_type="transfer",
        payee="1-to-1 Savings Transfer",
        amount=-250.0,
        transfer_account_id=sav["id"],
        db_path=empty_db_path,
    )
    one_mirror_id = int(u_one["transfer_tx_id"])
    d_one = import_statement_transaction(
        account_id=chk["id"],
        posted_date=dt2,
        amount=-250.0,
        payee="ACH TRANSFER 250",
        external_id="dl-1to1-250",
        db_path=empty_db_path,
    )
    reconcile_account(
        account_id=chk["id"],
        window_start=dt1,
        window_end=dt2,
        pair_overrides=[{"downloaded_tx_id": d_one["id"], "user_tx_id": u_one["id"]}],
        db_path=empty_db_path,
    )
    assert _get_tx(one_mirror_id, db_path=empty_db_path)["transfer_tx_id"] == d_one["id"]

    resp_rest_one = api_client.post(f"/api/transactions/{u_one['id']}/restore")
    assert resp_rest_one.status_code == 200
    sav_txs_final = list_transactions(account_id=sav["id"], db_path=empty_db_path)
    assert sorted(t["id"] for t in sav_txs_final) == sorted([sav_mirror_id, one_mirror_id])
    assert _get_tx(one_mirror_id, db_path=empty_db_path)["transfer_tx_id"] == u_one["id"]
    d_one_after = _get_tx(d_one["id"], db_path=empty_db_path)
    assert d_one_after["transfer_tx_id"] is None
    assert d_one_after["transfer_account_id"] is None
    assert d_one_after["tx_type"] == "cash_out"


def test_p1_10_reconcile_counterpart_onto_split_mirror_leg_preserves_parent_and_restores(
    empty_db_path: Path,
):
    """
    P1-10 + P0-01 (counterpart reconcile onto split mirror leg):
    Reconciling an account (`ben_ira`) by matching a downloaded row onto a split-transfer mirror
    leg (`m_ben`) MUST NOT overwrite the counterpart split parent (`u_check` in `Checking`).
    It re-points `transaction_splits.transfer_tx_id` to `dl_ben`, preserves `u_check` amount/splits,
    preserves retirement distribution category (`rmd`) on `dl_ben`, and unwinds cleanly on both
    `restore_transaction(m_ben)` and `restore_transaction(u_check)`.
    """
    cur_yr, prior_dec31, dt1, dt2 = _ytd_safe_dates()
    ids = _seed_pair_check_and_iras(empty_db_path, cur_yr, prior_dec31)

    dl_ben = import_statement_transaction(
        account_id=ids["ben"],
        posted_date=dt1,
        amount=-1_200.0,
        payee="BEN IRA RMD ACH",
        external_id="dl-ben-rmd-1200",
        db_path=empty_db_path,
    )

    u_check = create_transaction(
        account_id=ids["chk"],
        posted_date=dt1,
        tx_type="cash_in",
        payee="Net Ben IRA RMD After Tax",
        amount=900.0,
        splits=[
            {"category": "rmd", "amount": 1_200.0, "transfer_account_id": ids["ben"]},
            {"category": "taxes", "amount": -300.0},
        ],
        db_path=empty_db_path,
    )
    m_ben_id = int(u_check["splits"][0]["transfer_tx_id"])

    reconcile_account(
        account_id=ids["ben"],
        window_start=dt1,
        window_end=dt2,
        pair_overrides=[{"user_tx_id": m_ben_id, "downloaded_tx_id": dl_ben["id"]}],
        db_path=empty_db_path,
    )

    # Split parent in Checking must stay completely intact (`amount=900.0`, `is_split=True`, `reconciled=False`)
    u_check_after = _get_tx(u_check["id"], db_path=empty_db_path)
    assert u_check_after["amount"] == pytest.approx(900.0)
    assert u_check_after["is_split"] is True
    assert u_check_after["transfer_tx_id"] is None
    assert u_check_after["reconciled"] is False
    assert sum(float(s["amount"]) for s in u_check_after["splits"]) == pytest.approx(900.0)
    assert u_check_after["splits"][0]["transfer_tx_id"] == dl_ben["id"]
    assert u_check_after["version"] == u_check["version"] + 1

    dl_ben_after = _get_tx(dl_ben["id"], db_path=empty_db_path)
    assert dl_ben_after["tx_type"] == "transfer"
    assert dl_ben_after["category"] == "rmd"
    assert dl_ben_after["transfer_account_id"] == ids["chk"]
    assert dl_ben_after["transfer_tx_id"] == u_check["id"]
    assert dl_ben_after["amount"] == pytest.approx(-1_200.0)

    led = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"]
    assert led[ids["chk"]]["cash_balance"] == pytest.approx(20_900.0)
    assert led[ids["ben"]]["cash_balance"] == pytest.approx(98_800.0)
    tel = compute_register_cash_flow_telemetry(reference_date=dt2, db_path=empty_db_path)
    assert tel["beneficiary_rmd_withdrawn_ytd"] == pytest.approx(1_200.0)

    # Restore `m_ben` in Ben IRA: unwinds `dl_ben` to plain cash_out and re-points split leg to `m_ben`
    restore_transaction(m_ben_id, db_path=empty_db_path)
    u_check_restored = _get_tx(u_check["id"], db_path=empty_db_path)
    assert u_check_restored["amount"] == pytest.approx(900.0)
    assert u_check_restored["is_split"] is True
    assert u_check_restored["transfer_tx_id"] is None
    assert u_check_restored["splits"][0]["transfer_tx_id"] == m_ben_id

    m_ben_restored = _get_tx(m_ben_id, db_path=empty_db_path)
    assert m_ben_restored["reconcile_status"] == "active"
    assert m_ben_restored["category"] == "rmd"
    assert m_ben_restored["transfer_tx_id"] == u_check["id"]

    dl_ben_demoted = _get_tx(dl_ben["id"], db_path=empty_db_path)
    assert dl_ben_demoted["tx_type"] == "cash_out"
    assert dl_ben_demoted["category"] == "essential"
    assert dl_ben_demoted["transfer_account_id"] is None
    assert dl_ben_demoted["transfer_tx_id"] is None

    # Now verify cross-account double reconcile (`ben_ira` THEN `chk`) + `restore_transaction(u_check)`
    dl_ben_2 = create_transaction(
        account_id=ids["ben"],
        posted_date=dt1,
        tx_type="cash_out",
        payee="BEN IRA RMD ACH 2",
        amount=-1_200.0,
        entry_source="downloaded",
        external_id="dl-ben-rmd-2",
        db_path=empty_db_path,
    )
    reconcile_account(
        account_id=ids["ben"],
        window_start=dt1,
        window_end=dt2,
        pair_overrides=[{"user_tx_id": m_ben_id, "downloaded_tx_id": dl_ben_2["id"]}],
        db_path=empty_db_path,
    )
    dl_chk = create_transaction(
        account_id=ids["chk"],
        posted_date=dt1,
        tx_type="cash_in",
        payee="CHECK DEPOSIT 900",
        amount=900.0,
        entry_source="downloaded",
        external_id="dl-chk-900",
        db_path=empty_db_path,
    )
    reconcile_account(
        account_id=ids["chk"],
        window_start=dt1,
        window_end=dt2,
        pair_overrides=[{"downloaded_tx_id": dl_chk["id"], "user_tx_id": u_check["id"]}],
        db_path=empty_db_path,
    )
    assert _get_tx(dl_chk["id"], db_path=empty_db_path)["splits"][0]["transfer_tx_id"] == dl_ben_2["id"]
    assert _get_tx(dl_ben_2["id"], db_path=empty_db_path)["transfer_tx_id"] == dl_chk["id"]

    restore_transaction(u_check["id"], db_path=empty_db_path)
    assert _get_tx(u_check["id"], db_path=empty_db_path)["splits"][0]["transfer_tx_id"] == dl_ben_2["id"]
    assert _get_tx(dl_ben_2["id"], db_path=empty_db_path)["transfer_tx_id"] == u_check["id"]
    assert _get_tx(dl_ben_2["id"], db_path=empty_db_path)["category"] == "rmd"
    dl_chk_after = _get_tx(dl_chk["id"], db_path=empty_db_path)
    assert dl_chk_after["is_split"] is False
    assert dl_chk_after["splits"] == []
    assert dl_chk_after["category"] == "other_inflow"
    assert dl_chk_after["transfer_tx_id"] is None
    assert dl_chk_after["transfer_account_id"] is None


# ---------------------------------------------------------------------------
# P1-32 + Class Guard 3: Universal Stale `expected_version -> HTTP 409` Matrix
# ---------------------------------------------------------------------------


def test_p1_32_universal_stale_expected_version_409_concurrency_matrix(
    api_client: TestClient, empty_db_path: Path, tmp_path: Path
):
    """
    P1-32 + Class Guard 3:
    Verifies stale `expected_version` / `expected_versions` returns `HTTP 409` (or `ConflictError`)
    and preserves rows untouched across profile, snapshot export with `gdrive_sync_path`, accounts,
    `record_account_download_metadata`, transactions, CapEx, portfolio strategies, and bulk actions.
    """
    cur_yr, _, dt1, dt2 = _ytd_safe_dates()

    # 1. Profile `PATCH /api/profile` & `POST /api/snapshot/export?gdrive_sync_path=...`
    prof0 = get_user_profile(db_path=empty_db_path)
    p_ver0 = int(prof0["version"])
    r_prof_ok = api_client.patch(
        "/api/profile",
        json={"person_1_name": "Alex", "expected_version": p_ver0},
    )
    assert r_prof_ok.status_code == 200
    p_ver1 = r_prof_ok.json()["version"]
    assert p_ver1 == p_ver0 + 1
    assert api_client.patch("/api/profile", json={"person_1_name": "Stale", "expected_version": p_ver0}).status_code == 409

    gdrive_dir = tmp_path.parent / f"{tmp_path.name}_gdrive"
    gdrive_dir.mkdir(parents=True, exist_ok=True)
    gdrive_file = gdrive_dir / "gdrive_snap.json"
    try:
        assert (
            api_client.post(
                "/api/snapshot/export",
                params={"gdrive_sync_path": str(gdrive_file), "expected_version": p_ver0},
            ).status_code
            == 409
        )
        r_exp_ok = api_client.post(
            "/api/snapshot/export",
            params={"gdrive_sync_path": str(gdrive_file), "expected_version": p_ver1},
        )
        assert r_exp_ok.status_code == 200
        assert r_exp_ok.json()["user_profile_version"] == p_ver1 + 1
        assert gdrive_file.is_file()
    finally:
        shutil.rmtree(gdrive_dir, ignore_errors=True)

    # 2. Portfolio Strategy `PUT /api/portfolio/strategy` & `PUT /api/portfolios/{id}/strategy`
    prim = get_portfolio(PRIMARY_PORTFOLIO_ID, db_path=empty_db_path)
    assert (
        api_client.put(
            "/api/portfolio/strategy",
            json={
                "sleeves": [{"ticker": "VTI", "target_weight_pct": 100.0, "trend_rule": "none"}],
                "expected_version": prim["version"] + 99,
            },
        ).status_code
        == 409
    )
    r_prim_ok = api_client.put(
        "/api/portfolio/strategy",
        json={
            "sleeves": [{"ticker": "VTI", "target_weight_pct": 100.0, "trend_rule": "none"}],
            "expected_version": prim["version"],
        },
    )
    assert r_prim_ok.status_code == 200
    assert r_prim_ok.json()["portfolio_version"] == prim["version"] + 1

    sec = create_portfolio("Secondary", db_path=empty_db_path)
    assert (
        api_client.put(
            f"/api/portfolios/{sec['id']}/strategy",
            json={
                "sleeves": [{"ticker": "BND", "target_weight_pct": 100.0, "trend_rule": "SMA"}],
                "expected_version": sec["version"] + 5,
            },
        ).status_code
        == 409
    )
    r_sec_ok = api_client.put(
        f"/api/portfolios/{sec['id']}/strategy",
        json={
            "sleeves": [{"ticker": "BND", "target_weight_pct": 100.0, "trend_rule": "SMA"}],
            "expected_version": sec["version"],
        },
    )
    assert r_sec_ok.status_code == 200
    assert r_sec_ok.json()["portfolio_version"] == sec["version"] + 1

    # 3. Account `PATCH`, `DELETE`, and `record_account_download_metadata`
    acct = create_account("Concurrency Checking", "checking", db_path=empty_db_path)
    a_v1 = int(acct["version"])
    with pytest.raises(ConflictError):
        record_account_download_metadata(
            acct["id"],
            download_start=dt1,
            download_end=dt2,
            expected_version=a_v1 + 1,
            db_path=empty_db_path,
        )
    assert (
        record_account_download_metadata(
            acct["id"],
            download_start=dt1,
            download_end=dt2,
            ledger_balance=500.0,
            expected_version=a_v1,
            db_path=empty_db_path,
        )
        is True
    )
    a_v2 = next(a["version"] for a in list_accounts(db_path=empty_db_path) if a["id"] == acct["id"])
    assert a_v2 == a_v1 + 1
    assert api_client.delete(f"/api/accounts/{acct['id']}", params={"expected_version": a_v1}).status_code == 409

    # 4. Transaction `PATCH`, `DELETE`, and Bulk Update/Delete `expected_versions`
    t1 = create_transaction(
        account_id=acct["id"],
        posted_date=dt1,
        tx_type="cash_out",
        payee="Coffee 1",
        amount=-5.0,
        category="dining",
        db_path=empty_db_path,
    )
    t2 = create_transaction(
        account_id=acct["id"],
        posted_date=dt2,
        tx_type="cash_out",
        payee="Coffee 2",
        amount=-6.0,
        category="dining",
        db_path=empty_db_path,
    )
    assert (
        api_client.patch(
            f"/api/transactions/{t1['id']}",
            json={"payee": "Stale", "expected_version": t1["version"] + 1},
        ).status_code
        == 409
    )
    # Bulk update: stale version on t2 aborts atomically (t1 must NOT be modified!)
    assert (
        api_client.post(
            "/api/transactions/bulk-update",
            json={
                "transaction_ids": [t1["id"], t2["id"]],
                "category": "groceries",
                "expected_versions": {str(t1["id"]): t1["version"], str(t2["id"]): t2["version"] + 1},
            },
        ).status_code
        == 409
    )
    assert _get_tx(t1["id"], db_path=empty_db_path)["category"] == "dining"
    r_bulk_upd_ok = api_client.post(
        "/api/transactions/bulk-update",
        json={
            "transaction_ids": [t1["id"], t2["id"]],
            "category": "groceries",
            "expected_versions": {str(t1["id"]): t1["version"], str(t2["id"]): t2["version"]},
        },
    )
    assert r_bulk_upd_ok.status_code == 200
    assert r_bulk_upd_ok.json()["updated_count"] == 2

    # Stale delete on single tx & bulk delete
    assert api_client.delete(f"/api/transactions/{t1['id']}", params={"expected_version": t1["version"]}).status_code == 409
    assert (
        api_client.post(
            "/api/transactions/bulk-delete",
            json={
                "transaction_ids": [t1["id"], t2["id"]],
                "expected_versions": {str(t1["id"]): t1["version"], str(t2["id"]): t2["version"] + 1},
            },
        ).status_code
        == 409
    )
    assert _get_tx(t1["id"], db_path=empty_db_path) is not None
    assert (
        api_client.delete(
            f"/api/transactions/{t1['id']}",
            params={"expected_version": t1["version"] + 1},
        ).status_code
        == 200
    )
    assert (
        api_client.post(
            "/api/transactions/bulk-delete",
            json={
                "transaction_ids": [t2["id"]],
                "expected_versions": {str(t2["id"]): t2["version"] + 1},
            },
        ).status_code
        == 200
    )

    # 5. CapEx `PATCH` & `DELETE`
    cx = create_capex_item(
        name="Car",
        origin_type="planned_future",
        cost=30_000.0,
        start_year=cur_yr + 2,
        db_path=empty_db_path,
    )
    assert api_client.delete(f"/api/capex/{cx['id']}", params={"expected_version": cx["version"] + 1}).status_code == 409
    assert any(it["id"] == cx["id"] for it in list_capex_items(db_path=empty_db_path))
    assert api_client.delete(f"/api/capex/{cx['id']}", params={"expected_version": cx["version"]}).status_code == 200
    assert not any(it["id"] == cx["id"] for it in list_capex_items(db_path=empty_db_path))

    # Account delete with fresh version succeeds
    assert api_client.delete(f"/api/accounts/{acct['id']}", params={"expected_version": a_v2}).status_code == 200


# ---------------------------------------------------------------------------
# P1-33 + Class Guard 4: `create_pre_migration_backup` Zero SQLite Leak Check
# ---------------------------------------------------------------------------


def test_p1_33_create_pre_migration_backup_zero_resource_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder
):
    """P1-33 + Class Guard 4: Verifies `create_pre_migration_backup` leaks zero SQLite handles."""
    db_file = tmp_path / "mig_backup.db"
    init_database(db_path=db_file)

    orig_connect = sqlite3.connect
    connect_calls = {"count": 0}

    def _fail_on_dst_connect(*args, **kwargs):
        connect_calls["count"] += 1
        if connect_calls["count"] == 2:
            raise sqlite3.OperationalError("simulated dst_conn open failure")
        return orig_connect(*args, **kwargs)

    bak_path = db_mod.create_pre_migration_backup(db_file, db_mod.APP_VERSION)
    monkeypatch.setattr(sqlite3, "connect", _fail_on_dst_connect)
    with pytest.raises(sqlite3.OperationalError, match="simulated dst_conn open failure"):
        db_mod.create_pre_migration_backup(db_file, "0.4.1")
    monkeypatch.undo()

    assert bak_path.is_file()
    with closing(sqlite3.connect(str(bak_path))) as chk:
        assert chk.execute("SELECT app_version FROM system_state WHERE id = 1").fetchone()[0] == db_mod.APP_VERSION

    res_warns = [w for w in recwarn if issubclass(w.category, ResourceWarning)]
    assert res_warns == [], f"SQLite ResourceWarning leak detected: {[str(w.message) for w in res_warns]}"

    # Run inside a child Python process with `-W error::ResourceWarning` so full interpreter GC runs cleanly
    probe_script = (
        "import sqlite3\n"
        "from pathlib import Path\n"
        "from ebenezer import database as db_mod\n"
        f"db_p = Path({str(db_file)!r})\n"
        "db_mod.create_pre_migration_backup(db_p, '0.4.2')\n"
        "orig = sqlite3.connect\n"
        "cnt = {'n': 0}\n"
        "def fail_second(*a, **kw):\n"
        "    cnt['n'] += 1\n"
        "    if cnt['n'] == 2:\n"
        "        raise sqlite3.OperationalError('sim')\n"
        "    return orig(*a, **kw)\n"
        "sqlite3.connect = fail_second\n"
        "try:\n"
        "    db_mod.create_pre_migration_backup(db_p, '0.4.3')\n"
        "except sqlite3.OperationalError:\n"
        "    pass\n"
    )
    proc = subprocess.run(
        [sys.executable, "-W", "error::ResourceWarning", "-c", probe_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Child process ResourceWarning check failed:\n{proc.stderr}"


def test_patch_transaction_move_account_across_cash_transfers_splits_securities_and_guards(
    api_client: TestClient, empty_db_path: Path
):
    """
    Verifies moving an existing transaction across accounts via `PATCH /api/transactions/{id}`:
      1. Plain cash + linked CapEx + `reconciled=True` moved from Account A to Account B:
         - Omitting `reconciled` resets `reconciled=False` on Account B while preserving the
           `capex_items.linked_transaction_id` link and updating `fingerprint` + both account ledgers;
         - `?inline=1` returns `affected_account_ids` and `running_cash_by_tx_id` covering BOTH
           the old and new accounts;
         - Duplicate fingerprint in the destination account fails fast (`HTTP 400`), and stale
           `expected_version` fails with `HTTP 409`.
      2. Moving a transaction that had `superseded_by_tx_id` pointing to it in Account A detaches
         `superseded_by_tx_id = NULL` in Account A, and attempting to move a `superseded` row itself
         fails with `HTTP 400`.
      3. Security share trade (`buy`) moves cleanly between investment accounts (`taxable` -> `roth`)
         and rejects moving to a non-investment account (`checking`) with `HTTP 400`.
      4. Paired 1-to-1 transfer (`A -> B`) moves to `C -> B` (updating the mirror's
         `transfer_account_id` and neutral mirror payee) AND supports an atomic in-place swap
         (`C -> B` swapped to `B -> C` with flipped sign, custom payee, and `external_id=None`)
         without `UNIQUE(fingerprint)` collision.
      5. Multi-leg split with paired transfer mirror moves cleanly from `A` to `C` (both partial
         `{"account_id": C}` and full `splits` update), rejects moving onto a split line's own
         `transfer_account_id`, rejects moving a child `is_split_mirror_leg` directly (`HTTP 400`),
         and passes lossless `ebenezer_backup_v1` export/restore validation.
    """
    from ebenezer.db.backup_io import export_backup_dict, import_backup_dict
    from ebenezer.db.connection import compute_transaction_fingerprint

    today = eastern_today()
    d1 = (today - timedelta(days=20)).isoformat()
    d2 = (today - timedelta(days=15)).isoformat()
    d3 = (today - timedelta(days=12)).isoformat()

    chk_a = create_account("Checking A", "checking", db_path=empty_db_path)
    chk_b = create_account("Checking B", "checking", db_path=empty_db_path)
    sav_c = create_account("Savings C", "savings", db_path=empty_db_path)
    taxable = create_account("Brokerage Tax", "taxable", db_path=empty_db_path)
    roth = create_account("Roth IRA", "roth", db_path=empty_db_path)

    anchor_a = create_transaction(
        account_id=chk_a["id"],
        posted_date=d1,
        tx_type="cash_in",
        payee="Opening Payroll A",
        amount=1_000.0,
        category="salary",
        db_path=empty_db_path,
    )
    anchor_b = create_transaction(
        account_id=chk_b["id"],
        posted_date=d1,
        tx_type="cash_in",
        payee="Opening Payroll B",
        amount=500.0,
        category="salary",
        db_path=empty_db_path,
    )

    # 1. Plain cash entry with CapEx link & reconciled=True moved from Checking A -> Checking B via `?inline=1`
    created_resp = api_client.post(
        "/api/transactions",
        json={
            "account_id": chk_a["id"],
            "posted_date": d2,
            "tx_type": "cash_out",
            "payee": "Appliance Warehouse",
            "amount": 325.50,
            "category": "capex",
            "reconciled": True,
            "capex_link": {
                "enabled": True,
                "name": "Washer Dryer",
                "recurrence_years": 12,
                "ongoing_annual_spend_delta": 0.0,
            },
        },
    )
    assert created_resp.status_code == 200, created_resp.text
    cash_tx = created_resp.json()
    old_fp = cash_tx["fingerprint"]

    move_inline = api_client.patch(
        f"/api/transactions/{cash_tx['id']}?inline=1",
        json={"account_id": chk_b["id"], "expected_version": cash_tx["version"]},
    )
    assert move_inline.status_code == 200, move_inline.text
    moved_body = move_inline.json()
    assert moved_body["account_id"] == chk_b["id"]
    assert moved_body["account_name"] == "Checking B"
    assert moved_body["reconciled"] is False
    assert moved_body["fingerprint"] != old_fp
    reg_ctx = moved_body["register_context"]
    assert sorted(reg_ctx["affected_account_ids"]) == sorted([chk_a["id"], chk_b["id"]])
    assert reg_ctx["running_cash_by_tx_id"][str(anchor_a["id"])] == pytest.approx(1_000.0)
    assert reg_ctx["running_cash_by_tx_id"][str(anchor_b["id"])] == pytest.approx(500.0)
    assert reg_ctx["running_cash_by_tx_id"][str(cash_tx["id"])] == pytest.approx(174.50)

    ledgers_after_1 = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"]
    assert ledgers_after_1[chk_a["id"]]["cash_balance"] == pytest.approx(1_000.0)
    assert ledgers_after_1[chk_b["id"]]["cash_balance"] == pytest.approx(174.50)

    with get_db_connection(db_path=empty_db_path, write=False) as rconn:
        linked_cx = rconn.execute(
            "SELECT id, name, cost FROM capex_items WHERE linked_transaction_id = ?",
            (cash_tx["id"],),
        ).fetchone()
    assert linked_cx is not None
    assert linked_cx["name"] == "Washer Dryer"

    # Stale expected_version returns 409; duplicate fingerprint in destination account returns 400
    stale_resp = api_client.patch(
        f"/api/transactions/{cash_tx['id']}",
        json={"account_id": chk_a["id"], "expected_version": cash_tx["version"]},
    )
    assert stale_resp.status_code == 409

    dup_in_a = create_transaction(
        account_id=chk_a["id"],
        posted_date=d2,
        tx_type="cash_out",
        payee="Appliance Warehouse",
        amount=325.50,
        category="shopping",
        db_path=empty_db_path,
    )
    dup_clash = api_client.patch(
        f"/api/transactions/{cash_tx['id']}",
        json={"account_id": chk_a["id"], "expected_version": moved_body["version"]},
    )
    assert dup_clash.status_code == 400
    assert "duplicate" in dup_clash.json()["detail"].lower()

    # 2. Moving an entry detaches `superseded_by_tx_id` on superseded rows in old account; superseded row itself cannot move
    with get_db_connection(db_path=empty_db_path, write=True) as wconn:
        wconn.execute(
            "UPDATE transactions SET reconcile_status = 'superseded', superseded_by_tx_id = ? WHERE id = ?",
            (anchor_a["id"], dup_in_a["id"]),
        )
    sup_move_err = api_client.patch(
        f"/api/transactions/{dup_in_a['id']}",
        json={"account_id": chk_b["id"]},
    )
    assert sup_move_err.status_code == 400
    assert "superseded" in sup_move_err.json()["detail"].lower()

    move_anchor = api_client.patch(
        f"/api/transactions/{anchor_a['id']}",
        json={"account_id": sav_c["id"], "reconciled": True},
    )
    assert move_anchor.status_code == 200, move_anchor.text
    assert move_anchor.json()["reconciled"] is True
    with get_db_connection(db_path=empty_db_path, write=False) as rconn:
        sup_row_chk = rconn.execute(
            "SELECT superseded_by_tx_id FROM transactions WHERE id = ?",
            (dup_in_a["id"],),
        ).fetchone()
    assert sup_row_chk["superseded_by_tx_id"] is None

    # 3. Security trade moves between investment accounts (`taxable` -> `roth`) and rejects `checking`
    sec_tx = create_transaction(
        account_id=taxable["id"],
        posted_date=d2,
        tx_type="buy",
        payee="Buy VTI",
        ticker="VTI",
        shares_delta=10.0,
        price_per_share=250.0,
        fee=0.0,
        db_path=empty_db_path,
    )
    bad_sec_move = api_client.patch(
        f"/api/transactions/{sec_tx['id']}",
        json={"account_id": chk_a["id"], "expected_version": sec_tx["version"]},
    )
    assert bad_sec_move.status_code == 400
    assert "investment account" in bad_sec_move.json()["detail"].lower()

    good_sec_move = api_client.patch(
        f"/api/transactions/{sec_tx['id']}",
        json={"account_id": roth["id"], "expected_version": sec_tx["version"]},
    )
    assert good_sec_move.status_code == 200, good_sec_move.text
    ledgers_sec = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"]
    assert ledgers_sec[taxable["id"]]["positions"] == []
    assert ledgers_sec[roth["id"]]["positions"][0]["ticker"] == "VTI"
    assert ledgers_sec[roth["id"]]["positions"][0]["shares"] == pytest.approx(10.0)

    # 4. Paired 1-to-1 transfer move (`chk_a -> chk_b` moved to `sav_c -> chk_b`) + atomic swap (`sav_c <-> chk_b`)
    xfer_tx = create_transaction(
        account_id=chk_a["id"],
        posted_date=d3,
        tx_type="transfer",
        payee="Account Transfer",
        amount=-200.0,
        transfer_account_id=chk_b["id"],
        db_path=empty_db_path,
    )
    mirror_id = int(xfer_tx["transfer_tx_id"])
    self_xfer_err = api_client.patch(
        f"/api/transactions/{xfer_tx['id']}",
        json={"account_id": chk_b["id"]},
    )
    assert self_xfer_err.status_code == 400
    assert "itself" in self_xfer_err.json()["detail"].lower()

    move_xfer = api_client.patch(
        f"/api/transactions/{xfer_tx['id']}",
        json={"account_id": sav_c["id"], "expected_version": xfer_tx["version"]},
    )
    assert move_xfer.status_code == 200, move_xfer.text
    with get_db_connection(db_path=empty_db_path, write=False) as rconn:
        m_row_1 = rconn.execute("SELECT * FROM transactions WHERE id = ?", (mirror_id,)).fetchone()
    assert int(m_row_1["account_id"]) == chk_b["id"]
    assert int(m_row_1["transfer_account_id"]) == sav_c["id"]
    assert m_row_1["payee"] == "Transfer — Savings C"

    # Force external_id=None and custom non-directional payee on both legs to test exact atomic swap collision safety
    custom_payee = "Bridge Cash Swap"
    with get_db_connection(db_path=empty_db_path, write=True) as wconn:
        for row_id, aid, amt in [(xfer_tx["id"], sav_c["id"], -200.0), (mirror_id, chk_b["id"], 200.0)]:
            fp_custom = compute_transaction_fingerprint(
                account_id=aid,
                posted_date=d3,
                amount=amt,
                payee=custom_payee,
                external_id=None,
                tx_type="transfer",
            )
            wconn.execute(
                "UPDATE transactions SET payee = ?, external_id = NULL, fingerprint = ? WHERE id = ?",
                (custom_payee, fp_custom, row_id),
            )
    swap_resp = api_client.patch(
        f"/api/transactions/{xfer_tx['id']}",
        json={
            "account_id": chk_b["id"],
            "transfer_account_id": sav_c["id"],
            "amount": 200.0,
            "payee": custom_payee,
        },
    )
    assert swap_resp.status_code == 200, swap_resp.text
    with get_db_connection(db_path=empty_db_path, write=False) as rconn:
        p_swapped = rconn.execute("SELECT * FROM transactions WHERE id = ?", (xfer_tx["id"],)).fetchone()
        m_swapped = rconn.execute("SELECT * FROM transactions WHERE id = ?", (mirror_id,)).fetchone()
    assert int(p_swapped["account_id"]) == chk_b["id"]
    assert int(p_swapped["transfer_account_id"]) == sav_c["id"]
    assert float(p_swapped["amount"]) == pytest.approx(200.0)
    assert int(m_swapped["account_id"]) == sav_c["id"]
    assert int(m_swapped["transfer_account_id"]) == chk_b["id"]
    assert float(m_swapped["amount"]) == pytest.approx(-200.0)

    # 5. Split transaction with paired transfer mirror: reject child mirror move & self-transfer, allow parent move
    split_tx = create_transaction(
        account_id=chk_a["id"],
        posted_date=d3,
        tx_type="cash_out",
        payee="Costco Cashback Split",
        amount=-150.0,
        splits=[
            {"amount": -100.0, "category": "groceries", "memo": "Food"},
            {"amount": -50.0, "category": "transfer", "memo": "Savings", "transfer_account_id": sav_c["id"]},
        ],
        db_path=empty_db_path,
    )
    sp_mirror_id = int(split_tx["splits"][1]["transfer_tx_id"])

    mirror_move_err = api_client.patch(
        f"/api/transactions/{sp_mirror_id}",
        json={"account_id": chk_b["id"]},
    )
    assert mirror_move_err.status_code == 400
    assert "parent split entry" in mirror_move_err.json()["detail"].lower()

    split_self_err = api_client.patch(
        f"/api/transactions/{split_tx['id']}",
        json={"account_id": sav_c["id"]},
    )
    assert split_self_err.status_code == 400
    assert "itself" in split_self_err.json()["detail"].lower()

    split_move_ok = api_client.patch(
        f"/api/transactions/{split_tx['id']}",
        json={"account_id": chk_b["id"], "expected_version": split_tx["version"]},
    )
    assert split_move_ok.status_code == 200, split_move_ok.text
    with get_db_connection(db_path=empty_db_path, write=False) as rconn:
        sp_m_row = rconn.execute("SELECT * FROM transactions WHERE id = ?", (sp_mirror_id,)).fetchone()
    assert int(sp_m_row["account_id"]) == sav_c["id"]
    assert int(sp_m_row["transfer_account_id"]) == chk_b["id"]

    # Lossless backup export & restore validation round-trip
    exported = export_backup_dict(db_path=empty_db_path)
    restored_db = empty_db_path.parent / "restored_after_moves.db"
    import_backup_dict(exported, import_mode="replace", db_path=restored_db)
    orig_ledgers = compute_account_ledgers(db_path=empty_db_path)["accounts_by_id"]
    rest_ledgers = compute_account_ledgers(db_path=restored_db)["accounts_by_id"]
    assert len(rest_ledgers) == len(orig_ledgers)
