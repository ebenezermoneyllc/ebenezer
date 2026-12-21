"""
Characterization pair evaluators for Ebenezer Money (`Pairs 1..5`).

Evaluates behavior across parallel implementations, recording `agree: true|false`
per input so consolidations surface every behavior change as an explicit, reviewable JSON diff.

Tests invoke `evaluate_pair_*` read-only in isolated `tmp_path` directories and NEVER write
into `tests/fixtures/`. Only `scripts/build_golden_register_snapshots.py` writes the JSON files.
"""

from __future__ import annotations

from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional
import unicodedata
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx

from tests._golden_harness import (
    FIXTURES_DIR,
    OFFLINE_EOD_FIXTURE,
    clone_seeded_template_db,
    deterministic_utc_clock,
    isolated_env,
    pin_ebenezer_wall_clock,
)
from tests.e2e._cdp_helper import (
    DESKTOP_VIEWPORT,
    CdpBrowser,
    LiveAppServer,
    find_chrome_binary,
    find_node_binary,
)
from ebenezer import ingestion, market_data, scheduler, tx_type_inference
from ebenezer.db import backup_io, categories_and_payees, connection, transactions
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    create_account,
    list_accounts,
    update_account,
)
from ebenezer.db.opening_and_restore import set_account_opening_setup
from ebenezer.db.profile_and_quotes import update_user_profile
from ebenezer.main import app
from ebenezer.moneydance_import import convert_moneydance_to_backup_dict
from ebenezer.ofx_parser import import_ofx_transactions
from ebenezer.quicken_import import convert_quicken_to_backup_dict
from ebenezer.simplefin_sync import sync_simplefin_transactions

REPO_ROOT = Path(__file__).resolve().parent.parent
CHARACTERIZATION_DIR = FIXTURES_DIR / "characterization"


# ==============================================================================
# Pair 1: `tx_type_inference.infer_tx_type` vs `normalize_register_fields(tx_type=None)`
# ==============================================================================


def _call_infer_tx_type(
    *,
    raw_action: str,
    ticker: str,
    shares: Optional[float],
    price: float,
    amount: Optional[float],
    category: str,
) -> Dict[str, Optional[str]]:
    try:
        inferred = tx_type_inference.infer_tx_type(
            raw_action=raw_action,
            ticker=ticker,
            shares_delta=shares,
            price_per_share=price,
            amount=amount,
            category=category,
            demote_unlinked_transfer=True,
            require_valid_quantities=True,
        )
        return {"tx_type": str(inferred), "error": None}
    except ValueError as exc:
        return {"tx_type": None, "error": str(exc)}


def _call_normalize_tx_type(
    *,
    raw_action: str,
    payee: str,
    ticker: str,
    shares: Optional[float],
    price: float,
    amount: Optional[float],
    category: str,
    preserve_explicit_security_amount: bool,
) -> Dict[str, Optional[str]]:
    try:
        res = transactions.normalize_register_fields(
            tx_type=None,
            payee=payee,
            amount=amount,
            category=category,
            ticker=ticker,
            asset_class=None,
            shares_delta=shares,
            price_per_share=price,
            fee=0.0,
            cost_basis_delta=None,
            transfer_account_id=None,
            raw_action=raw_action,
            preserve_explicit_security_amount=preserve_explicit_security_amount,
        )
        return {"tx_type": str(res["tx_type"]), "error": None}
    except ValueError as exc:
        return {"tx_type": None, "error": str(exc)}


def evaluate_pair1_tx_type_inference() -> Dict[str, Any]:
    """
    Compares `tx_type_inference.infer_tx_type` vs `transactions.normalize_register_fields(tx_type=None)`
    with `preserve_explicit_security_amount` in `{False, True}` across:
      - Full grid (`raw_action=""`): ticker `{"", "VTI", "CASH"}` × shares `{None, 0, 5, -5}`
        × price `{0, 250}` × amount `{None, 0, 100, -100}` × category `{"", "transfer", "Transfer", "dividend"}`
      - Action keyword slice: `{"reinvest shares", "journal", "redemption", "opening", "adjust"}`
        across ticker `{"", "VTI", "CASH"}` × shares `{None, 0, 5, -5}` × price `{0, 250}`
        × amount `{None, 0, 100, -100}` × category `{"", "transfer"}`.
    """
    tickers = ["", "VTI", "CASH"]
    shares_vals: List[Optional[float]] = [None, 0.0, 5.0, -5.0]
    prices = [0.0, 250.0]
    amounts: List[Optional[float]] = [None, 0.0, 100.0, -100.0]
    categories_full = ["", "transfer", "Transfer", "dividend"]
    action_keywords = ["reinvest shares", "journal", "redemption", "opening", "adjust"]

    cases: List[Dict[str, Any]] = []

    for ticker, sh, pr, amt, cat in itertools.product(
        tickers, shares_vals, prices, amounts, categories_full
    ):
        csv_res = _call_infer_tx_type(
            raw_action="",
            ticker=ticker,
            shares=sh,
            price=pr,
            amount=amt,
            category=cat,
        )
        norm_f = _call_normalize_tx_type(
            raw_action="",
            payee="Sample Payee",
            ticker=ticker,
            shares=sh,
            price=pr,
            amount=amt,
            category=cat,
            preserve_explicit_security_amount=False,
        )
        norm_t = _call_normalize_tx_type(
            raw_action="",
            payee="Sample Payee",
            ticker=ticker,
            shares=sh,
            price=pr,
            amount=amt,
            category=cat,
            preserve_explicit_security_amount=True,
        )
        agree = (
            csv_res["error"] is None
            and norm_f["error"] is None
            and norm_t["error"] is None
            and csv_res["tx_type"] == norm_f["tx_type"] == norm_t["tx_type"]
        ) or (
            csv_res["error"] is not None
            and csv_res["error"] == norm_f["error"] == norm_t["error"]
        )
        cases.append(
            {
                "input": {
                    "raw_action": "",
                    "ticker": ticker,
                    "shares": sh,
                    "price": pr,
                    "amount": amt,
                    "category": cat,
                },
                "csv_tx_type": csv_res,
                "normalize_preserve_false": norm_f,
                "normalize_preserve_true": norm_t,
                "agree": agree,
            }
        )

    for act, ticker, sh, pr, amt, cat in itertools.product(
        action_keywords, tickers, shares_vals, prices, amounts, ["", "transfer"]
    ):
        csv_res = _call_infer_tx_type(
            raw_action=act,
            ticker=ticker,
            shares=sh,
            price=pr,
            amount=amt,
            category=cat,
        )
        norm_f = _call_normalize_tx_type(
            raw_action=act,
            payee=act,
            ticker=ticker,
            shares=sh,
            price=pr,
            amount=amt,
            category=cat,
            preserve_explicit_security_amount=False,
        )
        norm_t = _call_normalize_tx_type(
            raw_action=act,
            payee=act,
            ticker=ticker,
            shares=sh,
            price=pr,
            amount=amt,
            category=cat,
            preserve_explicit_security_amount=True,
        )
        agree = (
            csv_res["error"] is None
            and norm_f["error"] is None
            and norm_t["error"] is None
            and csv_res["tx_type"] == norm_f["tx_type"] == norm_t["tx_type"]
        ) or (
            csv_res["error"] is not None
            and csv_res["error"] == norm_f["error"] == norm_t["error"]
        )
        cases.append(
            {
                "input": {
                    "raw_action": act,
                    "ticker": ticker,
                    "shares": sh,
                    "price": pr,
                    "amount": amt,
                    "category": cat,
                },
                "csv_tx_type": csv_res,
                "normalize_preserve_false": norm_f,
                "normalize_preserve_true": norm_t,
                "agree": agree,
            }
        )

    agree_count = sum(1 for c in cases if c["agree"])
    return {
        "pair": "pair1_tx_type_inference",
        "total_cases": len(cases),
        "agree_count": agree_count,
        "disagree_count": len(cases) - agree_count,
        "cases": cases,
    }


# ==============================================================================
# Pair 2: Cross-Importer 9-Event × 7-Path Matrix
# ==============================================================================

_PAIR2_EVENTS = (
    "buy",
    "sell",
    "dividend",
    "reinvested_dividend",
    "stock_split",
    "share_transfer_in",
    "interest",
    "fee",
    "account_to_account_transfer",
)

_PAIR2_PATHS = (
    "csv",
    "ofx_qfx",
    "quicken",
    "moneydance",
    "simplefin",
    "backup_json",
    "manual_api",
)


def _run_single_pair2_cell(event: str, path_name: str, work_dir: Path) -> Dict[str, Any]:
    """
    Seeds an identical baseline (`Brokerage` taxable with $10,000 cash + 20 sh VTI @ $200 = $4,000 basis,
    and `Checking` with $5,000 cash on `2025-01-01`), applies `event` on `2025-03-15` via `path_name`,
    and records the resulting non-opening transaction rows and net cash/share/basis deltas.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / f"{event}_{path_name}.db"
    clone_seeded_template_db(db_path)

    env_map = {
        "EBENEZER_DATA_DIR": str(work_dir),
        "EBENEZER_DB_PATH": str(db_path),
        "EBENEZER_SNAPSHOT_PATH": str(work_dir / "snap.json"),
        "EBENEZER_OFFLINE_MARKET_DATA": "1",
        "EBENEZER_OFFLINE_EOD_PATH": str(OFFLINE_EOD_FIXTURE),
        "EBENEZER_DISABLE_BACKGROUND_POLLING": "1",
        "FRED_API_KEY": None,
    }

    with isolated_env(env_map), deterministic_utc_clock():
        if path_name in ("csv", "ofx_qfx", "simplefin", "manual_api"):
            brok = create_account("Brokerage", "taxable", owner="person_1", db_path=db_path)
            chk = create_account("Checking", "checking", owner="person_1", db_path=db_path)
            set_account_opening_setup(
                brok["id"],
                as_of_date="2025-01-01",
                opening_cash_balance=10_000.0,
                opening_positions=[
                    {"ticker": "VTI", "shares": 20.0, "cost_basis_total": 4_000.0, "price_per_share": 200.0}
                ],
                db_path=db_path,
            )
            set_account_opening_setup(
                chk["id"],
                as_of_date="2025-01-01",
                opening_cash_balance=5_000.0,
                db_path=db_path,
            )
            brok_id = int(brok["id"])
            chk_id = int(chk["id"])

            if path_name == "csv":
                csv_by_event = {
                    "buy": "Date,Action,Symbol,Description,Quantity,Price,Amount\n2025-03-15,Buy,VTI,Buy VTI,10,250.00,-2500.00\n",
                    "sell": "Date,Action,Symbol,Description,Quantity,Price,Amount\n2025-03-15,Sell,VTI,Sell VTI,-4,260.00,1040.00\n",
                    "dividend": "Date,Action,Symbol,Description,Quantity,Price,Amount\n2025-03-15,Dividend,VTI,VTI Dividend,,,50.00\n",
                    "reinvested_dividend": "Date,Action,Symbol,Description,Quantity,Price,Amount\n2025-03-15,Reinvest Dividend,VTI,Reinvest VTI,0.2,250.00,0.00\n",
                    "stock_split": "Date,Action,Symbol,Description,Quantity,Price,Amount\n2025-03-15,Stock Split,VTI,2-for-1 Split,20,0.00,0.00\n",
                    "share_transfer_in": "Date,Action,Symbol,Description,Quantity,Price,Amount\n2025-03-15,Transfer In,VTI,Transfer Shares VTI,5,240.00,0.00\n",
                    "interest": "Date,Action,Symbol,Description,Quantity,Price,Amount\n2025-03-15,Interest,,Sweep Interest,,,12.50\n",
                    "fee": "Date,Action,Symbol,Description,Quantity,Price,Amount\n2025-03-15,Fee,,Account Fee,,,-15.00\n",
                }
                if event == "account_to_account_transfer":
                    ingestion.import_csv_transactions(
                        chk_id,
                        "Date,Description,Amount\n2025-03-15,Transfer to Brokerage,-500.00\n",
                        db_path=db_path,
                    )
                    ingestion.import_csv_transactions(
                        brok_id,
                        "Date,Description,Amount\n2025-03-15,Transfer from Checking,500.00\n",
                        db_path=db_path,
                    )
                else:
                    ingestion.import_csv_transactions(brok_id, csv_by_event[event], db_path=db_path)

            elif path_name == "ofx_qfx":
                def _wrap_inv_ofx(inner: str) -> str:
                    return (
                        "OFXHEADER:100\nDATA:OFXSGML\nVERSION:102\n\n<OFX>"
                        "<INVSTMTMSGSRSV1><INVSTMTTRNRS><TRNUID>1<STATUS><CODE>0<SEVERITY>INFO</STATUS>"
                        "<INVSTMTRS><DTASOF>20250331160000<CURDEF>USD"
                        "<INVACCTFROM><BROKERID>synth.example<ACCTID>B1</INVACCTFROM>"
                        f"<INVTRANLIST><DTSTART>20250301000000<DTEND>20250331160000{inner}</INVTRANLIST>"
                        "</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1></OFX>"
                    )

                ofx_by_event = {
                    "buy": _wrap_inv_ofx(
                        "<BUYSTOCK><INVBUY><INVTRAN><FITID>B1<DTTRADE>20250315100000<MEMO>Buy VTI</INVTRAN>"
                        "<SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID>"
                        "<UNITS>10<UNITPRICE>250.00<TOTAL>-2500.00<SUBACCTSEC>CASH<SUBACCTFUND>CASH</INVBUY><BUYTYPE>BUY</BUYSTOCK>"
                    ),
                    "sell": _wrap_inv_ofx(
                        "<SELLSTOCK><INVSELL><INVTRAN><FITID>S1<DTTRADE>20250315100000<MEMO>Sell VTI</INVTRAN>"
                        "<SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID>"
                        "<UNITS>-4<UNITPRICE>260.00<TOTAL>1040.00<SUBACCTSEC>CASH<SUBACCTFUND>CASH</INVSELL><SELLTYPE>SELL</SELLSTOCK>"
                    ),
                    "dividend": _wrap_inv_ofx(
                        "<INCOME><INVTRAN><FITID>D1<DTTRADE>20250315100000<MEMO>VTI Dividend</INVTRAN>"
                        "<SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID>"
                        "<INCOMETYPE>DIV<TOTAL>50.00<SUBACCTSEC>CASH<SUBACCTFUND>CASH</INCOME>"
                    ),
                    "reinvested_dividend": _wrap_inv_ofx(
                        "<REINVEST><INVTRAN><FITID>R1<DTTRADE>20250315100000<MEMO>Reinvest VTI</INVTRAN>"
                        "<SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID>"
                        "<INCOMETYPE>DIV<TOTAL>-50.00<SUBACCTSEC>CASH<UNITS>0.2<UNITPRICE>250.00</REINVEST>"
                    ),
                    "stock_split": _wrap_inv_ofx(
                        "<SPLIT><INVTRAN><FITID>SP1<DTTRADE>20250315100000<MEMO>2-for-1 Split</INVTRAN>"
                        "<SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID>"
                        "<SUBACCTSEC>CASH<OLDUNITS>20<NEWUNITS>40<NUMERATOR>2<DENOMINATOR>1</SPLIT>"
                    ),
                    "share_transfer_in": _wrap_inv_ofx(
                        "<TRANSFER><INVTRAN><FITID>TF1<DTTRADE>20250315100000<MEMO>Transfer Shares VTI</INVTRAN>"
                        "<SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID>"
                        "<SUBACCTSEC>CASH<UNITS>5<TFERACTION>IN<POSTYPE>LONG<AVGCOSTBASIS>240.00<UNITPRICE>240.00</TRANSFER>"
                    ),
                    "interest": _wrap_inv_ofx(
                        "<INVBANKTRAN><STMTTRN><TRNTYPE>INT<DTPOSTED>20250315100000<TRNAMT>12.50"
                        "<FITID>INT1<NAME>Sweep Interest</STMTTRN><SUBACCTFUND>CASH</INVBANKTRAN>"
                    ),
                    "fee": _wrap_inv_ofx(
                        "<INVEXPENSE><INVTRAN><FITID>FEE1<DTTRADE>20250315100000<MEMO>Account Fee</INVTRAN>"
                        "<SECID><UNIQUEID>VTI<UNIQUEIDTYPE>TICKER</SECID>"
                        "<TOTAL>-15.00<SUBACCTSEC>CASH<SUBACCTFUND>CASH</INVEXPENSE>"
                    ),
                }
                if event == "account_to_account_transfer":
                    chk_ofx = (
                        "OFXHEADER:100\nDATA:OFXSGML\nVERSION:102\n\n<OFX><BANKMSGSRSV1><STMTTRNRS><TRNUID>1"
                        "<STATUS><CODE>0<SEVERITY>INFO</STATUS><STMTRS><CURDEF>USD"
                        "<BANKACCTFROM><BANKID>1<ACCTID>C1<ACCTTYPE>CHECKING</BANKACCTFROM>"
                        "<BANKTRANLIST><DTSTART>20250301<DTEND>20250331"
                        "<STMTTRN><TRNTYPE>XFER<DTPOSTED>20250315<TRNAMT>-500.00<FITID>XF1<NAME>Transfer to Brokerage</STMTTRN>"
                        "</BANKTRANLIST></STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>"
                    )
                    brok_ofx = _wrap_inv_ofx(
                        "<INVBANKTRAN><STMTTRN><TRNTYPE>XFER<DTPOSTED>20250315<TRNAMT>500.00"
                        "<FITID>XF2<NAME>Transfer from Checking</STMTTRN><SUBACCTFUND>CASH</INVBANKTRAN>"
                    )
                    import_ofx_transactions(chk_id, chk_ofx, db_path=db_path)
                    import_ofx_transactions(brok_id, brok_ofx, db_path=db_path)
                else:
                    import_ofx_transactions(brok_id, ofx_by_event[event], db_path=db_path)

            elif path_name == "simplefin":
                # SimpleFIN Bridge carries cash-only bank/brokerage settlement items (`posted`, `amount`, `description`).
                sf_tx_by_event: Dict[str, Optional[List[Dict[str, Any]]]] = {
                    "buy": [
                        {
                            "acct": "SF-BROK",
                            "tx": {"id": "SF-B1", "posted": 1742040000, "amount": "-2500.00", "description": "YOU BOUGHT VTI"},
                        }
                    ],
                    "sell": [
                        {
                            "acct": "SF-BROK",
                            "tx": {"id": "SF-S1", "posted": 1742040000, "amount": "1040.00", "description": "YOU SOLD VTI"},
                        }
                    ],
                    "dividend": [
                        {
                            "acct": "SF-BROK",
                            "tx": {"id": "SF-D1", "posted": 1742040000, "amount": "50.00", "description": "DIVIDEND VTI"},
                        }
                    ],
                    "reinvested_dividend": [
                        {
                            "acct": "SF-BROK",
                            "tx": {"id": "SF-R1", "posted": 1742040000, "amount": "0.00", "description": "REINVEST DIVIDEND VTI"},
                        }
                    ],
                    "stock_split": [
                        {
                            "acct": "SF-BROK",
                            "tx": {"id": "SF-SP1", "posted": 1742040000, "amount": "0.00", "description": "STOCK SPLIT VTI"},
                        }
                    ],
                    "share_transfer_in": [
                        {
                            "acct": "SF-BROK",
                            "tx": {"id": "SF-TI1", "posted": 1742040000, "amount": "0.00", "description": "TRANSFER SHARES VTI"},
                        }
                    ],
                    "interest": [
                        {
                            "acct": "SF-BROK",
                            "tx": {"id": "SF-IN1", "posted": 1742040000, "amount": "12.50", "description": "INTEREST PAID"},
                        }
                    ],
                    "fee": [
                        {
                            "acct": "SF-BROK",
                            "tx": {"id": "SF-FE1", "posted": 1742040000, "amount": "-15.00", "description": "ACCOUNT MAINTENANCE FEE"},
                        }
                    ],
                    "account_to_account_transfer": [
                        {
                            "acct": "SF-CHK",
                            "tx": {"id": "SF-XF1", "posted": 1742040000, "amount": "-500.00", "description": "TRANSFER TO BROKERAGE"},
                        },
                        {
                            "acct": "SF-BROK",
                            "tx": {"id": "SF-XF2", "posted": 1742040000, "amount": "500.00", "description": "TRANSFER FROM CHECKING"},
                        },
                    ],
                }
                update_user_profile({"enable_simplefin": True}, db_path=db_path)
                items = sf_tx_by_event[event] or []
                brok_txs = [it["tx"] for it in items if it["acct"] == "SF-BROK"]
                chk_txs = [it["tx"] for it in items if it["acct"] == "SF-CHK"]
                sf_body = {
                    "errors": [],
                    "accounts": [
                        {"id": "SF-BROK", "name": "Brokerage", "currency": "USD", "transactions": brok_txs},
                        {"id": "SF-CHK", "name": "Checking", "currency": "USD", "transactions": chk_txs},
                    ],
                }
                orig_client = httpx.Client
                tr = httpx.MockTransport(lambda _req, b=sf_body: httpx.Response(200, json=b))
                dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
                with (
                    patch("socket.getaddrinfo", return_value=dns),
                    patch(
                        "httpx.Client",
                        lambda *a, t=tr, **kw: orig_client(transport=t, follow_redirects=False),
                    ),
                ):
                    sync_simplefin_transactions(
                        access_url="https://user:pass@bridge.simplefin.org/simplefin",
                        account_mappings={"SF-BROK": brok_id, "SF-CHK": chk_id},
                        db_path=db_path,
                    )

            elif path_name == "manual_api":
                api_payload_by_event = {
                    "buy": {
                        "account_id": brok_id,
                        "posted_date": "2025-03-15",
                        "tx_type": "buy",
                        "payee": "Buy VTI",
                        "ticker": "VTI",
                        "shares_delta": 10.0,
                        "price_per_share": 250.0,
                        "amount": -2500.0,
                    },
                    "sell": {
                        "account_id": brok_id,
                        "posted_date": "2025-03-15",
                        "tx_type": "sell",
                        "payee": "Sell VTI",
                        "ticker": "VTI",
                        "shares_delta": 4.0,
                        "price_per_share": 260.0,
                        "amount": 1040.0,
                    },
                    "dividend": {
                        "account_id": brok_id,
                        "posted_date": "2025-03-15",
                        "tx_type": "cash_in",
                        "payee": "VTI Dividend",
                        "category": "dividend",
                        "amount": 50.0,
                    },
                    "reinvested_dividend": {
                        "account_id": brok_id,
                        "posted_date": "2025-03-15",
                        "tx_type": "reinvest_div",
                        "payee": "Reinvest VTI",
                        "ticker": "VTI",
                        "shares_delta": 0.2,
                        "price_per_share": 250.0,
                        "amount": 0.0,
                    },
                    "stock_split": {
                        "account_id": brok_id,
                        "posted_date": "2025-03-15",
                        "tx_type": "stock_split",
                        "payee": "2-for-1 Split",
                        "ticker": "VTI",
                        "shares_delta": 20.0,
                        "amount": 0.0,
                    },
                    "share_transfer_in": {
                        "account_id": brok_id,
                        "posted_date": "2025-03-15",
                        "tx_type": "shares_in",
                        "payee": "Transfer Shares VTI",
                        "category": "transfer",
                        "ticker": "VTI",
                        "shares_delta": 5.0,
                        "price_per_share": 240.0,
                        "cost_basis_delta": 1200.0,
                        "amount": 0.0,
                    },
                    "interest": {
                        "account_id": brok_id,
                        "posted_date": "2025-03-15",
                        "tx_type": "cash_in",
                        "payee": "Sweep Interest",
                        "category": "interest",
                        "amount": 12.5,
                    },
                    "fee": {
                        "account_id": brok_id,
                        "posted_date": "2025-03-15",
                        "tx_type": "cash_out",
                        "payee": "Account Fee",
                        "category": "fees",
                        "amount": -15.0,
                    },
                    "account_to_account_transfer": {
                        "account_id": chk_id,
                        "posted_date": "2025-03-15",
                        "tx_type": "transfer",
                        "payee": "Transfer to Brokerage",
                        "category": "transfer",
                        "transfer_account_id": brok_id,
                        "amount": -500.0,
                    },
                }
                with TestClient(app) as client:
                    resp = client.post("/api/transactions", json=api_payload_by_event[event])
                    assert resp.status_code == 200, f"manual_api {event} failed: {resp.text}"

        elif path_name == "quicken":
            qk_head = (
                "\tDate\tAccount\tNum\tDescription\tMemo\tCategory\tAction\tSecurity\tSymbol\tShares\tPrice\tClr\tAmount\n"
                "\t1/1/2025\tBrokerage\t\tOpening Balance\t\t[Brokerage]\t\t\t\t\t\tR\t$10,000.00\n"
                "\t1/1/2025\tBrokerage\t\tOpening Shares\t\t\tShrsIn\tVanguard Total Stock\tVTI\t20\t200.00\tR\t$0.00\n"
                "\t1/1/2025\tChecking\t\tOpening Balance\t\t[Checking]\t\t\t\t\t\tR\t$5,000.00\n"
            )
            qk_line_by_event = {
                "buy": "\t3/15/2025\tBrokerage\t\tBuy VTI\t\t\tBuy\tVanguard Total Stock\tVTI\t10\t250.00\t\t($2,500.00)\n",
                "sell": "\t3/15/2025\tBrokerage\t\tSell VTI\t\t\tSell\tVanguard Total Stock\tVTI\t4\t260.00\t\t$1,040.00\n",
                "dividend": "\t3/15/2025\tBrokerage\t\tVTI Dividend\t\t_DivInc\tDiv\tVanguard Total Stock\tVTI\t\t\t\t$50.00\n",
                "reinvested_dividend": "\t3/15/2025\tBrokerage\t\tReinvest VTI\t\t_DivInc\tReinvDiv\tVanguard Total Stock\tVTI\t0.2\t250.00\t\t$50.00\n",
                "stock_split": "\t3/15/2025\tBrokerage\t\t2-for-1 Split\t\t\tStkSplit\tVanguard Total Stock\tVTI\t20\t\t\t$0.00\n",
                "share_transfer_in": "\t3/15/2025\tBrokerage\t\tTransfer Shares VTI\t\t\tShrsIn\tVanguard Total Stock\tVTI\t5\t240.00\t\t$0.00\n",
                "interest": "\t3/15/2025\tBrokerage\t\tSweep Interest\t\tInterest Inc\tIntInc\t\t\t\t\t\t$12.50\n",
                "fee": "\t3/15/2025\tBrokerage\t\tAccount Fee\t\tBank Charge\tMiscExp\t\t\t\t\t\t($15.00)\n",
                "account_to_account_transfer": (
                    "\t3/15/2025\tChecking\t\tTransfer to Brokerage\t\t[Brokerage]\t\t\t\t\t\t\t($500.00)\n"
                    "\t3/15/2025\tBrokerage\t\tTransfer from Checking\t\t[Checking]\tXIn\t\t\t\t\t\t$500.00\n"
                ),
            }
            bkp = convert_quicken_to_backup_dict(qk_head + qk_line_by_event[event])
            backup_io.import_backup_dict(bkp, db_path=db_path, import_mode="replace")

        elif path_name == "moneydance":
            base_items: List[Dict[str, Any]] = [
                {"obj_type": "curr", "id": "USD", "currid": "USD", "type": "c", "dec": "2", "isbase": "y", "rrate": "1.0"},
                {"obj_type": "curr", "id": "sec_vti", "type": "s", "dec": "4", "ticker": "VTI", "name": "VTI", "rrate": "0.004"},
                {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
                {"obj_type": "acct", "id": "b_chk", "type": "b", "parentid": "root", "name": "Checking", "currid": "USD", "sbal": "500000"},
                {"obj_type": "acct", "id": "v_brok", "type": "v", "parentid": "root", "name": "Brokerage", "currid": "USD", "sbal": "1400000"},
                {"obj_type": "acct", "id": "v_vti", "type": "s", "parentid": "v_brok", "name": "VTI", "currid": "sec_vti"},
                {"obj_type": "acct", "id": "i_div", "type": "i", "parentid": "root", "name": "Dividend"},
                {"obj_type": "acct", "id": "i_int", "type": "i", "parentid": "root", "name": "Interest"},
                {"obj_type": "acct", "id": "e_fee", "type": "e", "parentid": "root", "name": "Fees"},
                {"obj_type": "acct", "id": "e_open", "type": "e", "parentid": "root", "name": "Opening"},
                {
                    "obj_type": "txn",
                    "id": "tx_open_vti",
                    "acctid": "v_brok",
                    "dt": "20250101",
                    "desc": "Opening VTI",
                    "0.acctid": "v_vti",
                    "0.pamt": "-400000",
                    "0.samt": "200000",
                },
            ]
            md_event_items: Dict[str, List[Dict[str, Any]]] = {
                "buy": [
                    {"obj_type": "txn", "id": "ev1", "acctid": "v_brok", "dt": "20250315", "desc": "Buy VTI", "0.acctid": "v_vti", "0.pamt": "-250000", "0.samt": "100000"}
                ],
                "sell": [
                    {"obj_type": "txn", "id": "ev1", "acctid": "v_brok", "dt": "20250315", "desc": "Sell VTI", "0.acctid": "v_vti", "0.pamt": "104000", "0.samt": "-40000"}
                ],
                "dividend": [
                    {"obj_type": "txn", "id": "ev1", "acctid": "v_brok", "dt": "20250315", "desc": "VTI Dividend", "0.acctid": "i_div", "0.pamt": "5000", "0.samt": "-5000"}
                ],
                "reinvested_dividend": [
                    {
                        "obj_type": "txn",
                        "id": "ev1",
                        "acctid": "v_brok",
                        "dt": "20250315",
                        "desc": "Reinvest VTI",
                        "0.acctid": "i_div",
                        "0.pamt": "5000",
                        "0.samt": "-5000",
                        "1.acctid": "v_vti",
                        "1.pamt": "-5000",
                        "1.samt": "2000",
                    }
                ],
                "stock_split": [
                    {"obj_type": "csplit", "id": "sp1", "curr_id": "sec_vti", "dt": "20250315", "num": "2", "den": "1"}
                ],
                "share_transfer_in": [
                    {
                        "obj_type": "txn",
                        "id": "ev1",
                        "acctid": "v_brok",
                        "dt": "20250315",
                        "desc": "Transfer Shares VTI",
                        "0.acctid": "v_vti",
                        "0.pamt": "-120000",
                        "0.samt": "50000",
                        "1.acctid": "e_open",
                        "1.pamt": "120000",
                        "1.samt": "-120000",
                    }
                ],
                "interest": [
                    {"obj_type": "txn", "id": "ev1", "acctid": "v_brok", "dt": "20250315", "desc": "Sweep Interest", "0.acctid": "i_int", "0.pamt": "1250", "0.samt": "-1250"}
                ],
                "fee": [
                    {"obj_type": "txn", "id": "ev1", "acctid": "v_brok", "dt": "20250315", "desc": "Account Fee", "0.acctid": "e_fee", "0.pamt": "-1500", "0.samt": "1500"}
                ],
                "account_to_account_transfer": [
                    {
                        "obj_type": "txn",
                        "id": "ev1",
                        "acctid": "b_chk",
                        "dt": "20250315",
                        "desc": "Transfer to Brokerage",
                        "0.acctid": "v_brok",
                        "0.pamt": "-50000",
                        "0.samt": "50000",
                        "0.splittype": "xfr",
                    }
                ],
            }
            md_doc = {"all_items": base_items + md_event_items[event]}
            bkp = convert_moneydance_to_backup_dict(md_doc)
            backup_io.import_backup_dict(bkp, db_path=db_path, import_mode="replace")

        elif path_name == "backup_json":
            # Export a canonical manual_api DB and re-import through `import_backup_dict`
            seed_dir = work_dir / "bkp_seed"
            _run_single_pair2_cell(event, "manual_api", seed_dir)
            exported = backup_io.export_backup_dict(seed_dir / f"{event}_manual_api.db")
            backup_io.import_backup_dict(exported, db_path=db_path, import_mode="replace")

        ledgers = compute_account_ledgers(db_path=db_path)
        acct_by_name = {str(a["name"]): a for a in ledgers["accounts"]}
        brok_led = acct_by_name["Brokerage"]
        chk_led = acct_by_name["Checking"]
        vti_pos = next((p for p in brok_led["positions"] if p["ticker"] == "VTI"), None)

        with connection.get_db_connection(db_path=db_path, write=False) as conn:
            ev_rows = conn.execute(
                """
                SELECT a.name AS acct_name, t.tx_type, t.category, t.amount, t.shares_delta, t.cost_basis_delta
                FROM transactions t
                JOIN accounts a ON a.id = t.account_id
                WHERE t.posted_date = '2025-03-15'
                ORDER BY a.name ASC, t.id ASC
                """
            ).fetchall()

        recorded_rows = [
            {
                "account": str(r["acct_name"]),
                "tx_type": str(r["tx_type"]),
                "category": str(r["category"]),
                "amount": round(float(r["amount"] or 0.0), 2),
                "shares_delta": round(float(r["shares_delta"] or 0.0), 6),
                "cost_basis_delta": (
                    round(float(r["cost_basis_delta"]), 2)
                    if r["cost_basis_delta"] is not None
                    else None
                ),
            }
            for r in ev_rows
        ]
        brok_cash_delta = round(float(brok_led["cash_balance"]) - 10_000.0, 2)
        chk_cash_delta = round(float(chk_led["cash_balance"]) - 5_000.0, 2)
        vti_shares_delta = round((float(vti_pos["shares"]) if vti_pos else 0.0) - 20.0, 6)
        vti_basis_delta = round((float(vti_pos["cost_basis_total"]) if vti_pos else 0.0) - 4_000.0, 2)

        return {
            "rows": recorded_rows,
            "brokerage_cash_delta": brok_cash_delta,
            "checking_cash_delta": chk_cash_delta,
            "vti_shares_delta": vti_shares_delta,
            "vti_basis_delta": vti_basis_delta,
        }


def evaluate_pair2_cross_importer_events(work_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Evaluates the 9 economic events across all 7 entry paths and records agreement per event."""
    own_tmp = tempfile.TemporaryDirectory(prefix="wc_char_p2_") if work_dir is None else None
    base = Path(own_tmp.name) if own_tmp is not None else Path(work_dir)  # type: ignore[arg-type]
    try:
        events_out: List[Dict[str, Any]] = []
        for ev in _PAIR2_EVENTS:
            by_path: Dict[str, Any] = {}
            for p_name in _PAIR2_PATHS:
                by_path[p_name] = _run_single_pair2_cell(ev, p_name, base / f"{ev}_{p_name}")

            full_sigs = {
                (
                    tuple(
                        (r["account"], r["tx_type"], r["category"], r["amount"], r["shares_delta"], r["cost_basis_delta"])
                        for r in cell["rows"]
                    ),
                    cell["brokerage_cash_delta"],
                    cell["checking_cash_delta"],
                    cell["vti_shares_delta"],
                    cell["vti_basis_delta"],
                )
                for cell in by_path.values()
            }
            ledger_sigs_non_sfin = {
                (
                    cell["brokerage_cash_delta"],
                    cell["checking_cash_delta"],
                    cell["vti_shares_delta"],
                    cell["vti_basis_delta"],
                )
                for p_name, cell in by_path.items()
                if p_name != "simplefin"
            }
            events_out.append(
                {
                    "event": ev,
                    "agree": len(full_sigs) == 1,
                    "non_simplefin_ledger_deltas_agree": len(ledger_sigs_non_sfin) == 1,
                    "paths": by_path,
                }
            )

        agree_count = sum(1 for e in events_out if e["agree"])
        return {
            "pair": "pair2_cross_importer_events",
            "total_cases": len(events_out),
            "agree_count": agree_count,
            "disagree_count": len(events_out) - agree_count,
            "events": events_out,
        }
    finally:
        if own_tmp is not None:
            own_tmp.cleanup()


# ==============================================================================
# Pair 3: Text-Key Normalization Across 9 Sites (SQLite + Python + Node JS)
# ==============================================================================


def _eval_js_nfc_lower_batch(inputs: List[str]) -> Dict[str, List[str]]:
    """
    Evaluates the real `ebenezer/static/js/eb_text_key.js` `key(s)` (the helper behind
    `WC.text.key` in `register_filter_sort.js`) and the register search token split
    (`key(s).split(" ").filter(Boolean)`) in Node without modifying any file under `ebenezer/`.
    """
    node_bin = find_node_binary()
    if not node_bin:
        raise RuntimeError("Node.js binary is required to evaluate JS WC.text.key.")
    js_path = REPO_ROOT / "ebenezer" / "static" / "js" / "eb_text_key.js"
    node_script = (
        "const fs = require('fs');\n"
        "const vm = require('vm');\n"
        "const ctx = {};\n"
        "vm.runInNewContext(fs.readFileSync(process.argv[1], 'utf8'), ctx);\n"
        "const key = ctx.EB_TEXT_KEY.key;\n"
        "const inputs = JSON.parse(process.argv[2]);\n"
        "const raw = inputs.map((s) => key(s));\n"
        "const tokenized = inputs.map((s) => key(s).split(' ').filter(Boolean).join(' '));\n"
        "process.stdout.write(JSON.stringify({ raw, tokenized }));\n"
    )
    proc = subprocess.run(
        [node_bin, "-e", node_script, str(js_path), json.dumps(inputs)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def evaluate_pair3_text_key_normalization(work_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Records normalized string keys across all 9 sites:
      1. `sqlite_wc_lower` (`SELECT EB_LOWER(?)`)
      2. `normalize_payee_match_pattern`
      3. `match_payee_rule_input` (whether `match_payee_rule(s, ...)` matches NFC single-space rule)
      4. `match_payee_rule_pattern` (effective pattern when rule stores raw `s` in `exact` mode)
      5. `upsert_payee_rule_match_pattern`
      6. `upsert_payee_rule_normalized_payee`
      7. `update_payee_rule_match_pattern`
      8. `autocomplete_query_needle` (whether `list_payee_autocomplete_suggestions(query=s)` matches NFC single-space row)
      9. `register_search_tokens` (`build_register_search_where_clause(s)` joined tokens)
     10. `js_nfc_lower` (`eb_text_key.js` `key(s)`, i.e. `WC.text.key`, evaluated in Node)
    """
    samples = [
        ("nfc_accent", "Café Bistro"),
        ("nfd_accent", unicodedata.normalize("NFD", "Café Bistro")),
        ("german_eszett", "GROßMARKT STRAßE"),
        ("turkish_capital_i_dot", "İSTANBUL MARKET"),
        ("fi_ligature", "ﬁdelityﬁnancial"),
        ("full_width_latin", "ＶＡＮＧＵＡＲＤ　ＥＴＦ"),
        ("nbsp_between_words", "Whole\u00a0Foods\u00a0Market"),
        ("tabs_and_newlines", "\tTrader\t\tJoe's\nStore "),
        ("doubled_and_leading_spaces", "  Cafe   du    Monde  "),
    ]
    raw_inputs = [s for _, s in samples]
    js_out = _eval_js_nfc_lower_batch(raw_inputs)

    own_tmp = tempfile.TemporaryDirectory(prefix="wc_char_p3_") if work_dir is None else None
    base = Path(own_tmp.name) if own_tmp is not None else Path(work_dir)  # type: ignore[arg-type]
    try:
        db_path = base / "pair3.db"
        with isolated_env(
            {
                "EBENEZER_DATA_DIR": str(base),
                "EBENEZER_DB_PATH": str(db_path),
                "EBENEZER_OFFLINE_MARKET_DATA": "1",
                "EBENEZER_DISABLE_BACKGROUND_POLLING": "1",
            }
        ):
            connection.init_database(db_path)
            acct = create_account("Checking", "checking", db_path=db_path)
            cases: List[Dict[str, Any]] = []

            for idx, (label, s) in enumerate(samples):
                canonical_nfc_single_space = " ".join(
                    unicodedata.normalize("NFC", s).strip().lower().split()
                )
                with connection.get_db_connection(db_path=db_path, write=False) as conn:
                    wc_lower_val = str(conn.execute("SELECT EB_LOWER(?)", (s,)).fetchone()[0])

                norm_pat = categories_and_payees.normalize_payee_match_pattern(s)
                matches_canonical_rule = (
                    categories_and_payees.match_payee_rule(
                        s,
                        [
                            {
                                "id": 1,
                                "match_pattern": canonical_nfc_single_space,
                                "match_mode": "exact",
                                "category": "dining",
                                "source": "manual",
                            }
                        ],
                    )
                    is not None
                )
                rule_with_raw_matches_canonical = (
                    categories_and_payees.match_payee_rule(
                        canonical_nfc_single_space,
                        [
                            {
                                "id": 2,
                                "match_pattern": s,
                                "match_mode": "exact",
                                "category": "dining",
                                "source": "manual",
                            }
                        ],
                    )
                    is not None
                )

                upsert_db = base / f"up_{idx}.db"
                connection.init_database(upsert_db)
                created_rule = categories_and_payees.upsert_payee_rule(
                    s,
                    "dining",
                    normalized_payee=s,
                    match_mode="exact",
                    db_path=upsert_db,
                )
                upd_db = base / f"upd_{idx}.db"
                connection.init_database(upd_db)
                seed_rule = categories_and_payees.upsert_payee_rule(
                    f"seed_rule_{idx}",
                    "dining",
                    match_mode="exact",
                    db_path=upd_db,
                )
                updated_rule = categories_and_payees.update_payee_rule(
                    int(seed_rule["id"]),
                    {"match_pattern": s},
                    db_path=upd_db,
                )

                # Test autocomplete query against a transaction whose payee is canonical NFC single-space
                sub_db = base / f"ac_{idx}.db"
                connection.init_database(sub_db)
                sub_acct = create_account("SubChk", "checking", db_path=sub_db)
                transactions.create_transaction(
                    sub_acct["id"],
                    "2025-03-10",
                    canonical_nfc_single_space,
                    -10.0,
                    tx_type="cash_out",
                    category="dining",
                    db_path=sub_db,
                )
                ac_hits = categories_and_payees.list_payee_autocomplete_suggestions(
                    db_path=sub_db, query=s
                )
                ac_matched = len(ac_hits) > 0

                _, search_params = categories_and_payees.build_register_search_where_clause(s)
                # Every token appends 7 LIKE params (`%tok%`), so extract distinct token strings in order:
                search_tokens = [p[1:-1] for p in search_params[::7]]
                search_joined = " ".join(search_tokens)

                js_raw = js_out["raw"][idx]
                js_tok = js_out["tokenized"][idx]

                # Check whether all string-returning key normalizers produce the exact same string
                # AND both boolean matchers (`autocomplete`, `match_payee_rule`) succeed:
                string_outputs = {
                    "sqlite_wc_lower": wc_lower_val,
                    "normalize_payee_match_pattern": norm_pat,
                    "upsert_match_pattern": str(created_rule["match_pattern"]),
                    "upsert_normalized_payee_lower": str(created_rule["normalized_payee"]).lower(),
                    "update_match_pattern": str(updated_rule["match_pattern"]),
                    "register_search_joined": search_joined,
                    "js_nfc_lower": js_raw,
                    "js_search_tokenized": js_tok,
                }
                all_strings_equal = len(set(string_outputs.values())) == 1
                agree = bool(
                    all_strings_equal
                    and matches_canonical_rule
                    and rule_with_raw_matches_canonical
                    and ac_matched
                )
                cases.append(
                    {
                        "label": label,
                        "input": s,
                        "outputs": {
                            **string_outputs,
                            "match_payee_rule_input_matches_nfc": matches_canonical_rule,
                            "match_payee_rule_pattern_matches_nfc": rule_with_raw_matches_canonical,
                            "autocomplete_query_matches_nfc_row": ac_matched,
                        },
                        "agree": agree,
                    }
                )
                assert acct["id"] > 0

        agree_count = sum(1 for c in cases if c["agree"])
        return {
            "pair": "pair3_text_key_normalization",
            "total_cases": len(cases),
            "agree_count": agree_count,
            "disagree_count": len(cases) - agree_count,
            "cases": cases,
        }
    finally:
        if own_tmp is not None:
            own_tmp.cleanup()


# ==============================================================================
# Pair 4: Yahoo Availability Gate Across All Guarded Callers
# ==============================================================================


def evaluate_pair4_yahoo_availability_gate(work_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Tests every Yahoo-gated function across `market_data.py`, `backup_io.py`, and `scheduler.py`
    under the 4 availability states (`neither`, `rate_limited`, `unreachable`, `both`) with a
    mocked Yahoo session, recording whether a live HTTP call is attempted (`network_call_attempted`).

    Under a unified `yahoo_live_requests_allowed()` gate, a live request should be attempted ONLY
    in `neither` (`expected_pattern = {"neither": True, "rate_limited": False, "unreachable": False, "both": False}`).
    `agree` records whether the function's 4-state behavior matches that canonical gate pattern.
    """
    own_tmp = tempfile.TemporaryDirectory(prefix="wc_char_p4_") if work_dir is None else None
    base = Path(own_tmp.name) if own_tmp is not None else Path(work_dir)  # type: ignore[arg-type]

    states = (
        ("neither", False, False),
        ("rate_limited", True, False),
        ("unreachable", False, True),
        ("both", True, True),
    )
    canonical_pattern = {
        "neither": True,
        "rate_limited": False,
        "unreachable": False,
        "both": False,
    }

    class _MockYahooResp:
        status_code = 200
        headers: Dict[str, str] = {}

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Dict[str, Any]:
            return {
                "chart": {
                    "result": [
                        {
                            "meta": {"regularMarketPrice": 250.0, "chartPreviousClose": 248.0},
                            "timestamp": [1742477400, 1742477700],
                            "indicators": {
                                "quote": [
                                    {
                                        "open": [249.0, 249.5],
                                        "close": [249.5, 250.0],
                                    }
                                ],
                                "adjclose": [{"adjclose": [249.5, 250.0]}],
                            },
                        }
                    ],
                    "error": None,
                }
            }

    # Tuesday 2025-03-25 14:30 UTC (10:30 EDT, regular NYSE session open). Pinned across every
    # loaded `ebenezer.*` module (including `finance.date_utils`), so the recorded gate pattern
    # never depends on whether the suite runs during NYSE hours, the settling window, or at night.
    pair4_session_utc = datetime(2025, 3, 25, 14, 30, 0, tzinfo=timezone.utc)

    def _run_target(fn_name: str, state_dir: Path, rl: bool, ur: bool) -> bool:
        state_dir.mkdir(parents=True, exist_ok=True)
        db_path = state_dir / "gate.db"
        calls: List[str] = []

        class _MockSession:
            def get(self, url: str, **_kwargs: Any) -> _MockYahooResp:
                calls.append(str(url))
                return _MockYahooResp()

        class _SyncThread:
            def __init__(self, target=None, args=(), kwargs=None, **_kw: Any) -> None:
                self._target = target
                self._args = args
                self._kwargs = kwargs or {}

            def start(self) -> None:
                if self._target is not None:
                    self._target(*self._args, **self._kwargs)

        with isolated_env(
            {
                "EBENEZER_DATA_DIR": str(state_dir),
                "EBENEZER_DB_PATH": str(db_path),
                "EBENEZER_SNAPSHOT_PATH": str(state_dir / "snap.json"),
                "EBENEZER_OFFLINE_MARKET_DATA": "0",
                "EBENEZER_OFFLINE_EOD_PATH": None,
                "EBENEZER_DISABLE_BACKGROUND_POLLING": "0",
                "FRED_API_KEY": None,
            }
        ):
            connection.init_database(db_path)
            market_data.reset_yahoo_rate_limit_state()
            with market_data._INTRADAY_SESSION_LOCK:
                market_data._INTRADAY_SESSION_CACHE.clear()
                market_data._INTRADAY_INFLIGHT_KEYS.clear()
            market_data._FRED_CACHE = None
            market_data._FRED_LAST_FETCH_TIME = 0.0

            if fn_name in (
                "refresh_intraday_quotes",
                "refresh_all_market_data",
                "backfill_historical_register_prices",
                "scheduler_evaluate_and_run_due_polls",
            ):
                acct = create_account("Brokerage", "taxable", db_path=db_path)
                with connection.get_db_connection(db_path=db_path, write=True) as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) "
                        "VALUES ('VTI', '2025-03-20', 250.0, 250.0, 250.0, 0.04, 'eod')"
                    )
                transactions.create_transaction(
                    acct["id"],
                    "2024-01-10",
                    "Buy VTI",
                    -2500.0,
                    tx_type="buy",
                    ticker="VTI",
                    shares_delta=10.0,
                    price_per_share=250.0,
                    db_path=db_path,
                )
                update_user_profile(
                    {
                        "market_poll_interval": "Daily",
                        "daily_update_time": "00:00",
                        "intraday_poll_interval": "15m",
                        "tracked_market_tickers": "VTI",
                    },
                    db_path=db_path,
                )

            seed_bkp: Optional[Dict[str, Any]] = None
            if fn_name == "backup_io_import_backup_dict":
                bkp = backup_io.export_backup_dict(db_path)
                bkp["tables"]["accounts"] = [
                    {"id": 1, "name": "Brok", "account_type": "taxable", "owner": "person_1"}
                ]
                bkp["tables"]["transactions"] = [
                    {
                        "id": 1,
                        "account_id": 1,
                        "posted_date": "2025-02-10",
                        "tx_type": "buy",
                        "payee": "Buy VTI",
                        "amount": -2500.0,
                        "category": "investment",
                        "ticker": "VTI",
                        "shares_delta": 10.0,
                        "price_per_share": 250.0,
                        "fee": 0.0,
                        "cost_basis_delta": 2500.0,
                    }
                ]
                seed_bkp = bkp

            with (
                patch.object(market_data, "_get_yahoo_session", lambda *_a, **_kw: _MockSession()),
                patch.object(market_data, "_pace_yahoo_request", lambda: None),
                patch.object(market_data, "is_yahoo_rate_limited", lambda: rl),
                patch.object(market_data, "is_yahoo_unreachable", lambda: ur),
                patch.object(scheduler, "is_yahoo_rate_limited", lambda: rl),
                pin_ebenezer_wall_clock(pair4_session_utc),
                patch.object(market_data.threading, "Thread", _SyncThread),
                patch.object(time, "sleep", lambda _s: None),
            ):
                try:
                    if fn_name == "download_ticker_data":
                        market_data.download_ticker_data("VTI")
                    elif fn_name == "fetch_intraday_session_sparklines":
                        market_data.fetch_intraday_session_sparklines(
                            [("VTI", "2025-03-25")],
                            db_path=db_path,
                            allow_network=True,
                        )
                    elif fn_name == "refresh_intraday_quotes":
                        market_data.refresh_intraday_quotes(db_path=db_path, force=True)
                    elif fn_name == "schedule_intraday_session_warmup":
                        market_data.schedule_intraday_session_warmup(
                            [("VTI", "2025-03-25")],
                            db_path=db_path,
                        )
                    elif fn_name == "fetch_fred_latest_rf_by_month":
                        market_data.fetch_fred_latest_rf_by_month({"2025-01": 0.04}, force=True)
                    elif fn_name == "try_seed_register_tickers":
                        market_data.try_seed_register_tickers(["VTI"], db_path=db_path)
                    elif fn_name == "ensure_market_data_seeded":
                        market_data.ensure_market_data_seeded(db_path=db_path)
                    elif fn_name == "refresh_all_market_data":
                        market_data.refresh_all_market_data(db_path=db_path)
                    elif fn_name == "backfill_historical_register_prices":
                        market_data.backfill_historical_register_prices(db_path=db_path)
                    elif fn_name == "backup_io_import_backup_dict":
                        assert seed_bkp is not None
                        backup_io.import_backup_dict(
                            seed_bkp, db_path=db_path, import_mode="replace"
                        )
                    elif fn_name == "scheduler_evaluate_and_run_due_polls":
                        scheduler.evaluate_and_run_due_polls(force_market=False, db_path=db_path)
                    else:
                        raise ValueError(f"Unknown Pair 4 target: {fn_name}")
                except Exception:
                    pass

        return len(calls) > 0

    targets = (
        "download_ticker_data",
        "fetch_intraday_session_sparklines",
        "refresh_intraday_quotes",
        "schedule_intraday_session_warmup",
        "fetch_fred_latest_rf_by_month",
        "try_seed_register_tickers",
        "ensure_market_data_seeded",
        "refresh_all_market_data",
        "backfill_historical_register_prices",
        "backup_io_import_backup_dict",
        "scheduler_evaluate_and_run_due_polls",
    )

    try:
        cases: List[Dict[str, Any]] = []
        for fn_name in targets:
            attempted_by_state: Dict[str, bool] = {}
            for st_label, rl, ur in states:
                attempted_by_state[st_label] = _run_target(
                    fn_name, base / f"{fn_name}_{st_label}", rl, ur
                )
            agree = attempted_by_state == canonical_pattern
            cases.append(
                {
                    "function": fn_name,
                    "network_call_attempted": attempted_by_state,
                    "agree": agree,
                }
            )
        agree_count = sum(1 for c in cases if c["agree"])
        return {
            "pair": "pair4_yahoo_availability_gate",
            "canonical_expected": canonical_pattern,
            "total_cases": len(cases),
            "agree_count": agree_count,
            "disagree_count": len(cases) - agree_count,
            "cases": cases,
        }
    finally:
        market_data.reset_yahoo_rate_limit_state()
        if own_tmp is not None:
            own_tmp.cleanup()


# ==============================================================================
# Pair 5: Dialog Account `<select>` Option Builders in Headless Chrome
# ==============================================================================


def evaluate_pair5_dialog_account_selects(work_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Boots headless Chrome once against a seeded DB containing open + closed accounts and
    historical closed-account entries/transfers/splits/CapEx, and records the option list of
    every `<dialog>` account `<select>` across `show_hidden` (`false` / `true`) × `add` / `edit_open`
    / `edit_closed`.
    """
    if not find_chrome_binary() or not find_node_binary():
        raise RuntimeError("Headless Chrome and Node.js are required for Pair 5.")

    own_tmp = tempfile.TemporaryDirectory(prefix="wc_char_p5_") if work_dir is None else None
    base = Path(own_tmp.name) if own_tmp is not None else Path(work_dir)  # type: ignore[arg-type]

    try:
        data_dir = base / "p5_data"
        data_dir.mkdir(parents=True, exist_ok=True)
        db_path = data_dir / "p5.db"
        clone_seeded_template_db(db_path)

        env_map = {
            "EBENEZER_DATA_DIR": str(data_dir),
            "EBENEZER_DB_PATH": str(db_path),
            "EBENEZER_SNAPSHOT_PATH": str(data_dir / "snap.json"),
            "EBENEZER_OFFLINE_MARKET_DATA": "1",
            "EBENEZER_OFFLINE_EOD_PATH": str(OFFLINE_EOD_FIXTURE),
            "EBENEZER_DISABLE_BACKGROUND_POLLING": "1",
            "FRED_API_KEY": None,
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
            "HTTP_PROXY": None,
            "HTTPS_PROXY": None,
            "http_proxy": None,
            "https_proxy": None,
        }

        with isolated_env(env_map):
            update_user_profile(
                {"person_1_name": "Alex", "profile_configured": True, "enable_simplefin": True},
                db_path=db_path,
            )
            open_chk = create_account("Open Checking", "checking", owner="person_1", db_path=db_path)
            open_sav = create_account("Open Savings", "savings", owner="person_1", db_path=db_path)
            open_brok = create_account("Open Brokerage", "taxable", owner="person_1", db_path=db_path)
            closed_chk = create_account("Closed Checking", "checking", owner="person_1", db_path=db_path)
            closed_brok = create_account("Closed Brokerage", "taxable", owner="person_1", db_path=db_path)

            for aid in (open_chk["id"], open_sav["id"], open_brok["id"], closed_chk["id"], closed_brok["id"]):
                set_account_opening_setup(
                    aid, as_of_date="2025-01-01", opening_cash_balance=5_000.0, db_path=db_path
                )

            tx_open = transactions.create_transaction(
                open_chk["id"],
                "2025-02-10",
                "Open Grocery",
                -50.0,
                tx_type="cash_out",
                category="groceries",
                db_path=db_path,
            )
            tx_closed = transactions.create_transaction(
                closed_chk["id"],
                "2025-02-11",
                "Closed Grocery",
                -40.0,
                tx_type="cash_out",
                category="groceries",
                db_path=db_path,
            )
            tx_xfer_closed = transactions.create_transaction(
                open_chk["id"],
                "2025-02-12",
                "Transfer to Closed",
                -200.0,
                tx_type="transfer",
                category="transfer",
                transfer_account_id=closed_chk["id"],
                db_path=db_path,
            )
            tx_split_closed = transactions.create_transaction(
                open_chk["id"],
                "2025-02-13",
                "Split With Closed Transfer",
                -150.0,
                tx_type="cash_out",
                category="split",
                splits=[
                    {"amount": -100.0, "category": "transfer", "transfer_account_id": closed_chk["id"]},
                    {"amount": -50.0, "category": "groceries"},
                ],
                db_path=db_path,
            )
            with TestClient(app) as seed_client:
                cx_open_resp = seed_client.post(
                    "/api/capex",
                    json={
                        "name": "Open Roof",
                        "origin_type": "planned_future",
                        "cost": -10_000.0,
                        "target_date": "2028-06-01",
                        "funding_account_id": open_sav["id"],
                    },
                )
                assert cx_open_resp.status_code == 200, cx_open_resp.text
                cx_open = cx_open_resp.json()
                cx_closed_resp = seed_client.post(
                    "/api/capex",
                    json={
                        "name": "Historical Car",
                        "origin_type": "planned_future",
                        "cost": -8_000.0,
                        "target_date": "2028-09-01",
                        "funding_account_id": closed_chk["id"],
                    },
                )
                assert cx_closed_resp.status_code == 200, cx_closed_resp.text
                cx_closed = cx_closed_resp.json()

            # Now mark the two closed accounts as closed (`is_closed = True`)
            update_account(closed_chk["id"], {"is_closed": True}, db_path=db_path)
            update_account(closed_brok["id"], {"is_closed": True}, db_path=db_path)

            id_to_name = {
                str(a["id"]): str(a["name"]) for a in list_accounts(db_path=db_path)
            }

            server = LiveAppServer(app).start()
            browser = CdpBrowser(server.base_url, base / "chrome").start()
            try:
                browser.set_viewport(DESKTOP_VIEWPORT)
                browser.goto("/#accounts")

                ids_js = json.dumps(
                    {
                        "idToName": id_to_name,
                        "openChkId": int(open_chk["id"]),
                        "closedChkId": int(closed_chk["id"]),
                        "txOpenId": int(tx_open["id"]),
                        "txClosedId": int(tx_closed["id"]),
                        "txXferClosedId": int(tx_xfer_closed["id"]),
                        "txSplitClosedId": int(tx_split_closed["id"]),
                        "cxOpenId": int(cx_open["id"]),
                        "cxClosedId": int(cx_closed["id"]),
                    }
                )

                raw_matrix = browser.eval_js(
                    f"""(async () => {{
                        const cfg = {ids_js};
                        const mapOptVal = (rawVal) => {{
                            const s = String(rawVal ?? "");
                            if (s === "") return "<none>";
                            if (s === "0") return "<multi-account>";
                            if (s.startsWith("xfer:")) {{
                                const aid = s.slice("xfer:".length);
                                return "xfer:" + (cfg.idToName[aid] || aid);
                            }}
                            return cfg.idToName[s] || s;
                        }};
                        const readSelect = (sel) => {{
                            if (!sel) return [];
                            return Array.from(sel.options)
                                .map((o) => mapOptVal(o.value))
                                .filter((v) => !v.startsWith("cat:") && (
                                    v === "<none>" ||
                                    v === "<multi-account>" ||
                                    v.startsWith("xfer:") ||
                                    Object.values(cfg.idToName).includes(v)
                                ));
                        }};
                        const readSplitTransferOpts = () => {{
                            const sel = document.querySelector('#tx-splits-rows select[data-split-field="target"]');
                            if (!sel) return [];
                            return Array.from(sel.options)
                                .map((o) => String(o.value || ""))
                                .filter((v) => v.startsWith("xfer:"))
                                .map(mapOptVal);
                        }};
                        const closeAllDialogs = () => {{
                            document.querySelectorAll("dialog[open]").forEach((d) => d.close());
                        }};

                        const snapshots = [];
                        for (const showHidden of [false, true]) {{
                            window.location.hash = "#accounts";
                            await new Promise((r) => setTimeout(r, 60));
                            const tog = document.getElementById("show-closed-accounts-toggle");
                            if (tog && tog.checked !== showHidden) {{
                                tog.click();
                                await new Promise((r) => setTimeout(r, 60));
                            }}
                            WC.accounts.syncAllDialogAccountSelects();

                            // 1. Add mode across account/import/reconcile/opening/simplefin/csv-mapper/capex dialogs
                            document.getElementById("btn-add-register-entry").click();
                            const txTypeSel = document.getElementById("tx-add-type");
                            txTypeSel.value = "transfer";
                            txTypeSel.dispatchEvent(new Event("change", {{ bubbles: true }}));
                            const addXferOpts = readSelect(document.getElementById("tx-add-transfer-account"));
                            txTypeSel.value = "cash_out";
                            txTypeSel.dispatchEvent(new Event("change", {{ bubbles: true }}));
                            const splitChk = document.getElementById("tx-is-split-toggle");
                            if (splitChk && !splitChk.checked) {{
                                splitChk.checked = true;
                                splitChk.dispatchEvent(new Event("change", {{ bubbles: true }}));
                            }}
                            const addSplitTargets = readSplitTransferOpts();
                            if (splitChk && splitChk.checked) {{
                                splitChk.checked = false;
                                splitChk.dispatchEvent(new Event("change", {{ bubbles: true }}));
                            }}
                            const capexChk = document.getElementById("tx-is-capex-toggle");
                            if (capexChk && !capexChk.checked) {{
                                capexChk.checked = true;
                                capexChk.dispatchEvent(new Event("change", {{ bubbles: true }}));
                            }}
                            const addTxOpts = {{
                                tx_add_account: readSelect(document.getElementById("tx-add-account")),
                                tx_add_transfer_account: addXferOpts,
                                tx_split_transfer_targets: addSplitTargets,
                                tx_capex_funding_account: readSelect(document.getElementById("tx-capex-funding-account")),
                            }};
                            closeAllDialogs();

                            await WC.modals.openEbenezerCsvMapper({{
                                accountId: cfg.openChkId,
                                filename: "sample.csv",
                                csvText: "Date,Description,Amount\\n2025-03-01,Test,-10.00\\n",
                                preview: {{
                                    headers: ["Date", "Description", "Amount"],
                                    sample_rows: [["2025-03-01", "Test", "-10.00"]],
                                    resolved_mapping: {{ date_col: "Date", payee_col: "Description", amount_col: "Amount" }},
                                }},
                            }});
                            const csvOpenOpts = readSelect(document.getElementById("csv-mapper-account"));
                            closeAllDialogs();

                            await WC.modals.openEbenezerCsvMapper({{
                                accountId: cfg.closedChkId,
                                filename: "closed.csv",
                                csvText: "Date,Description,Amount\\n2025-03-01,Test,-10.00\\n",
                                preview: {{
                                    headers: ["Date", "Description", "Amount"],
                                    sample_rows: [["2025-03-01", "Test", "-10.00"]],
                                    resolved_mapping: {{ date_col: "Date", payee_col: "Description", amount_col: "Amount" }},
                                }},
                            }});
                            const csvClosedOpts = readSelect(document.getElementById("csv-mapper-account"));
                            closeAllDialogs();

                            WC.accounts.renderSimplefinPreviewAccounts([
                                {{ sfin_id: "SF1", name: "Ext Checking", org_name: "Bank", currency: "USD", balance: 100, tx_count: 1, matched_account_id: cfg.closedChkId }}
                            ]);
                            const sfinMapOpts = readSelect(document.querySelector('select[data-sfin-map-id="SF1"]'));

                            const staticDlgSelects = {{
                                opening_setup_account: readSelect(document.getElementById("opening-setup-account")),
                                reconcile_account: readSelect(document.getElementById("reconcile-account")),
                                import_account: readSelect(document.getElementById("import-account")),
                                simplefin_account: readSelect(document.getElementById("simplefin-account")),
                                simplefin_preview_map: sfinMapOpts,
                                csv_mapper_open_target: csvOpenOpts,
                                csv_mapper_closed_target: csvClosedOpts,
                            }};

                            // 2. Edit historical closed-account transaction, transfer-to-closed, and split-to-closed
                            await WC.accounts.openEditTransactionModalById(cfg.txOpenId);
                            const editOpenTxAcct = readSelect(document.getElementById("tx-add-account"));
                            closeAllDialogs();

                            await WC.accounts.openEditTransactionModalById(cfg.txClosedId);
                            const editClosedDlg = document.getElementById("transaction-add-dialog");
                            const editClosedTxAcct = editClosedDlg && editClosedDlg.open
                                ? readSelect(document.getElementById("tx-add-account"))
                                : ["<not-openable-while-hidden>"];
                            closeAllDialogs();

                            await WC.accounts.openEditTransactionModalById(cfg.txXferClosedId);
                            const editXferClosedOpts = readSelect(document.getElementById("tx-add-transfer-account"));
                            closeAllDialogs();

                            await WC.accounts.openEditTransactionModalById(cfg.txSplitClosedId);
                            const editSplitClosedOpts = readSplitTransferOpts();
                            closeAllDialogs();

                            // 3. CapEx dialog funding account select (add vs edit_open vs edit_closed)
                            window.location.hash = "#projections";
                            await new Promise((r) => setTimeout(r, 80));
                            WC.projections.openAddCapexDialog();
                            const capexAddOpts = readSelect(document.getElementById("capex-edit-funding-account"));
                            closeAllDialogs();

                            WC.projections.openEditCapexDialogById(cfg.cxOpenId);
                            const capexEditOpenOpts = readSelect(document.getElementById("capex-edit-funding-account"));
                            closeAllDialogs();

                            WC.projections.openEditCapexDialogById(cfg.cxClosedId);
                            const capexEditClosedOpts = readSelect(document.getElementById("capex-edit-funding-account"));
                            closeAllDialogs();

                            snapshots.push({{
                                show_hidden: showHidden,
                                add_mode: {{
                                    ...addTxOpts,
                                    ...staticDlgSelects,
                                    capex_edit_funding_account: capexAddOpts,
                                }},
                                edit_open_mode: {{
                                    tx_add_account: editOpenTxAcct,
                                    capex_edit_funding_account: capexEditOpenOpts,
                                }},
                                edit_closed_historical_mode: {{
                                    tx_add_account_on_closed_tx: editClosedTxAcct,
                                    tx_add_transfer_account_to_closed: editXferClosedOpts,
                                    tx_split_transfer_target_to_closed: editSplitClosedOpts,
                                    capex_edit_funding_account_closed: capexEditClosedOpts,
                                }},
                            }});
                        }}
                        return snapshots;
                    }})()""",
                    await_promise=True,
                )
                browser.assert_clean("pair5_dialog_account_selects")
            finally:
                browser.close()
                server.stop()

        expected_open = ["Open Checking", "Open Savings", "Open Brokerage"]
        expected_all = [
            "Open Checking",
            "Open Savings",
            "Open Brokerage",
            "Closed Checking",
            "Closed Brokerage",
        ]
        cases: List[Dict[str, Any]] = []
        for snap in raw_matrix:
            sh = bool(snap["show_hidden"])
            add_m = snap["add_mode"]
            edit_open_m = snap["edit_open_mode"]
            hist_m = snap["edit_closed_historical_mode"]

            # Evaluate agreement within each of the 3 declarative policy families:
            # (a) `active_only` selects exclude closed accounts regardless of `show_hidden` or closed target:
            active_only_sets = [
                [o for o in add_m[k] if not o.startswith("<")]
                for k in (
                    "tx_add_account",
                    "tx_capex_funding_account",
                    "import_account",
                    "simplefin_account",
                    "simplefin_preview_map",
                    "csv_mapper_open_target",
                    "csv_mapper_closed_target",
                    "capex_edit_funding_account",
                )
            ] + [
                [o for o in edit_open_m["capex_edit_funding_account"] if not o.startswith("<")],
                [o for o in hist_m["capex_edit_funding_account_closed"] if not o.startswith("<")],
            ]
            active_only_agree = all(s == expected_open for s in active_only_sets)

            # (b) `respect_show_hidden` selects (`opening_setup_account`, `reconcile_account`) match
            # open accounts when `show_hidden` is False and all accounts when `show_hidden` is True:
            expected_rsh = expected_all if sh else expected_open
            respect_show_hidden_sets = [
                [o for o in add_m[k] if not o.startswith("<")]
                for k in ("opening_setup_account", "reconcile_account")
            ]
            respect_show_hidden_agree = all(s == expected_rsh for s in respect_show_hidden_sets)

            # (c) `preserve_historical_edit` register/transfer selects exclude closed accounts in
            # add/open-edit modes and preserve `Closed Checking` when editing historical rows:
            closed_preserved_flags = {
                "tx_add_account_on_closed_tx": "Closed Checking" in hist_m["tx_add_account_on_closed_tx"],
                "tx_add_transfer_account_to_closed": "Closed Checking" in hist_m["tx_add_transfer_account_to_closed"],
                "tx_split_transfer_target_to_closed": "xfer:Closed Checking" in hist_m["tx_split_transfer_target_to_closed"],
                "capex_edit_funding_account_closed": "Closed Checking" in hist_m["capex_edit_funding_account_closed"],
            }
            preserve_historical_edit_agree = (
                [o for o in add_m["tx_add_transfer_account"] if not o.startswith("<")]
                == ["Open Savings", "Open Brokerage"]
                and add_m["tx_split_transfer_targets"] == ["xfer:Open Brokerage", "xfer:Open Savings"]
                and edit_open_m["tx_add_account"] == expected_open
                and closed_preserved_flags["tx_add_account_on_closed_tx"] is True
                and closed_preserved_flags["tx_add_transfer_account_to_closed"] is True
                and closed_preserved_flags["tx_split_transfer_target_to_closed"] is True
                and closed_preserved_flags["capex_edit_funding_account_closed"] is False
            )

            cases.append(
                {
                    "show_hidden": sh,
                    "add_mode": add_m,
                    "edit_open_mode": edit_open_m,
                    "edit_closed_historical_mode": hist_m,
                    "closed_preserved_in_historical_edit": closed_preserved_flags,
                    "active_only_agree": active_only_agree,
                    "respect_show_hidden_agree": respect_show_hidden_agree,
                    "preserve_historical_edit_agree": preserve_historical_edit_agree,
                    "agree": bool(
                        active_only_agree
                        and respect_show_hidden_agree
                        and preserve_historical_edit_agree
                    ),
                }
            )

        agree_count = sum(1 for c in cases if c["agree"])
        return {
            "pair": "pair5_dialog_account_selects",
            "total_cases": len(cases),
            "agree_count": agree_count,
            "disagree_count": len(cases) - agree_count,
            "cases": cases,
        }
    finally:
        if own_tmp is not None:
            own_tmp.cleanup()


def write_all_characterization_pairs(
    output_dir: Path = CHARACTERIZATION_DIR,
    only_pair: str = "all",
) -> List[Path]:
    """Builds and writes characterization JSON artifacts into `tests/fixtures/characterization/`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    builders = (
        ("pair1", "pair1_tx_type_inference.json", evaluate_pair1_tx_type_inference),
        ("pair2", "pair2_cross_importer_events.json", evaluate_pair2_cross_importer_events),
        ("pair3", "pair3_text_key_normalization.json", evaluate_pair3_text_key_normalization),
        ("pair4", "pair4_yahoo_availability_gate.json", evaluate_pair4_yahoo_availability_gate),
        ("pair5", "pair5_dialog_account_selects.json", evaluate_pair5_dialog_account_selects),
    )
    written: List[Path] = []
    for key, filename, fn in builders:
        if only_pair not in ("all", key):
            continue
        payload = fn()
        dest = output_dir / filename
        dest.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written.append(dest)
    return written
