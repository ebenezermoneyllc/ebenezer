"""
Shared read-only golden register snapshot evaluator, T3 network/proxy outcome runner,
and structured per-field diff formatter for Ebenezer Money.

Tests call `run_register_scenario` and `run_t3_outcomes_suite` in isolated `tmp_path`
directories and NEVER write into `tests/fixtures/`. Only `scripts/build_golden_register_snapshots.py`
serializes snapshots to disk.
"""

from __future__ import annotations

import asyncio
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import socket
import sqlite3
import sys
import tempfile
import time
import types
from typing import Any, Dict, Iterator, List, Optional, Tuple
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
from starlette.requests import Request
from starlette.responses import Response

from ebenezer import database, market_data
from ebenezer.secrets_store import get_network_access_credentials_record
import ebenezer.db.accounts_and_portfolios as _db_accts
import ebenezer.db.backup_io as _db_bkp
import ebenezer.db.backup_validators as _db_bkp_val
import ebenezer.db.categories_and_payees as _db_cats
import ebenezer.db.connection as _db_conn
import ebenezer.db.opening_and_restore as _db_open
import ebenezer.db.profile_and_quotes as _db_prof
import ebenezer.db.reconcile_and_capex as _db_rec
import ebenezer.db.statement_import_matching as _db_stmt
import ebenezer.db.transactions as _db_tx
import ebenezer.moneydance_import as _md_imp
import ebenezer.quicken_import as _qk_imp
import ebenezer.simplefin_sync as _sf_imp
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers,
    create_account,
    list_accounts,
)
from ebenezer.db.backup_io import import_backup_dict
from ebenezer.db.categories_and_payees import (
    list_payee_rules,
    match_payee_rule,
    upsert_payee_rule,
)
from ebenezer.db.connection import get_db_connection, init_database
from ebenezer.db.opening_and_restore import (
    restore_transaction,
    set_account_opening_setup,
)
from ebenezer.db.profile_and_quotes import update_user_profile
from ebenezer.db.reconcile_and_capex import (
    preview_account_reconcile,
    reconcile_account,
)
from ebenezer.db.transactions import create_transaction, query_transactions
from ebenezer.ingestion import CSVValidationError, import_csv_transactions
from ebenezer.main import app, apply_security_headers
from ebenezer.moneydance_import import (
    convert_moneydance_to_backup_dict,
    preview_backup_import_dict,
)
from ebenezer.ofx_parser import build_ofx_canonical_batch, import_ofx_transactions
from ebenezer.quicken_import import convert_quicken_to_backup_dict
from ebenezer.simplefin_sync import SimpleFINError, sync_simplefin_transactions

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
INSTITUTIONS_DIR = FIXTURES_DIR / "institutions"
BURNDOWN_DIR = FIXTURES_DIR / "burndown"
GOLDEN_DIR = FIXTURES_DIR / "golden"
OFFLINE_EOD_FIXTURE = FIXTURES_DIR / "real_eod_prices.json.gz"

_UTC_CLOCK_TARGETS = (
    _db_conn,
    _db_accts,
    _db_bkp,
    _db_bkp_val,
    _db_cats,
    _db_open,
    _db_prof,
    _db_rec,
    _db_stmt,
    _db_tx,
    _md_imp,
    _qk_imp,
    _sf_imp,
    market_data,
)

_TEMPLATE_DB_TMPDIR: Optional[tempfile.TemporaryDirectory[str]] = None
_TEMPLATE_DB_PATH: Optional[Path] = None


def _get_or_build_seeded_template_db() -> Path:
    """Builds a fresh `init_database` + offline-EOD SQLite template once per process."""
    global _TEMPLATE_DB_TMPDIR, _TEMPLATE_DB_PATH
    if _TEMPLATE_DB_PATH is not None and _TEMPLATE_DB_PATH.is_file():
        return _TEMPLATE_DB_PATH
    tdir = tempfile.TemporaryDirectory(prefix="wc_golden_tpl_")
    td = Path(tdir.name)
    tpl_db = td / "template_seeded.db"
    with isolated_env(
        {
            "EBENEZER_DATA_DIR": str(td),
            "EBENEZER_DB_PATH": str(tpl_db),
            "EBENEZER_OFFLINE_MARKET_DATA": "1",
            "EBENEZER_OFFLINE_EOD_PATH": str(OFFLINE_EOD_FIXTURE),
            "EBENEZER_DISABLE_BACKGROUND_POLLING": "1",
            "FRED_API_KEY": None,
        }
    ):
        init_database(db_path=tpl_db)
        market_data.seed_offline_market_data_if_available(db_path=tpl_db)
    _TEMPLATE_DB_TMPDIR = tdir
    _TEMPLATE_DB_PATH = tpl_db
    return tpl_db


def clone_seeded_template_db(dest_db_path: Path) -> None:
    """Copies the pre-seeded offline-EOD SQLite template into `dest_db_path` in milliseconds."""
    tpl = _get_or_build_seeded_template_db()
    dest_db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(tpl))) as src_conn, closing(
        sqlite3.connect(str(dest_db_path))
    ) as dst_conn:
        src_conn.backup(dst_conn)


@contextmanager
def deterministic_utc_clock() -> Iterator[None]:
    """Replaces `utc_now_iso` across register/importer modules with a deterministic 2025 counter."""
    base = datetime(2025, 4, 1, 12, 0, 0, tzinfo=timezone.utc)
    seq = 0

    def _next_iso() -> str:
        nonlocal seq
        ts = (base + timedelta(seconds=seq)).strftime("%Y-%m-%dT%H:%M:%SZ")
        seq += 1
        return ts

    with ExitStack() as stack:
        for mod in _UTC_CLOCK_TARGETS:
            if hasattr(mod, "utc_now_iso"):
                stack.enter_context(patch.object(mod, "utc_now_iso", _next_iso))
        yield


class _RealDatetimeInstanceCheck(type):
    """Metaclass so `isinstance(real_datetime_obj, PinnedClock)` stays True inside patched modules."""

    def __instancecheck__(cls, instance: Any) -> bool:
        return isinstance(instance, datetime)


@contextmanager
def pin_ebenezer_wall_clock(now_utc: datetime) -> Iterator[None]:
    """
    Pins every `datetime.now()` / `datetime.datetime.now()` read across all loaded `ebenezer.*`
    modules to `now_utc`, so market-session, settlement, and `eastern_today()` logic follows one
    fixed instant instead of the machine clock. Covers both `from datetime import datetime` and
    `import datetime` (for example `ebenezer.finance.date_utils`) import styles.
    """
    if now_utc.tzinfo is None:
        raise ValueError("pin_ebenezer_wall_clock requires a timezone-aware datetime.")
    pinned_utc = now_utc.astimezone(timezone.utc)

    class _PinnedClock(datetime, metaclass=_RealDatetimeInstanceCheck):
        _wc_pinned_clock = True

        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return pinned_utc.astimezone().replace(tzinfo=None) if tz is None else pinned_utc.astimezone(tz)

        @classmethod
        def utcnow(cls):  # type: ignore[override]
            return pinned_utc.replace(tzinfo=None)

    import datetime as _dt_module

    proxy_attrs = {k: getattr(_dt_module, k) for k in dir(_dt_module) if not k.startswith("__")}
    proxy_attrs["datetime"] = _PinnedClock
    proxy_attrs["_wc_pinned_proxy"] = True
    dt_module_proxy = types.SimpleNamespace(**proxy_attrs)

    with ExitStack() as stack:
        for mod_name, mod in sorted(sys.modules.items()):
            if mod is None or not (mod_name == "ebenezer" or mod_name.startswith("ebenezer.")):
                continue
            current = getattr(mod, "datetime", None)
            # Nested pins (an outer test pin plus an inner harness pin) replace the outer value.
            if current is datetime or getattr(current, "_wc_pinned_clock", False):
                stack.enter_context(patch.object(mod, "datetime", _PinnedClock))
            elif current is _dt_module or getattr(current, "_wc_pinned_proxy", False):
                stack.enter_context(patch.object(mod, "datetime", dt_module_proxy))
        yield


@contextmanager
def isolated_env(overrides: Dict[str, Optional[str]]) -> Iterator[None]:
    """Sets environment variables for a block and restores exact prior state on exit."""
    saved: Dict[str, Optional[str]] = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, old_v in saved.items():
            if old_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_v


def eval_record_expr(payload: Any, expr: str) -> Any:
    """Evaluates a deterministic path expression (`a.b`, `items[*].field`, `|len`) on `payload`."""
    pipe_op: Optional[str] = None
    path_str = expr.strip()
    if "|" in path_str:
        path_str, pipe_op = [p.strip() for p in path_str.split("|", 1)]

    def _walk(curr: Any, parts: List[str]) -> Any:
        if not parts:
            return curr
        head = parts[0]
        tail = parts[1:]
        if head.endswith("[*]"):
            key = head[:-3]
            seq = curr[key] if key else curr
            if not isinstance(seq, list):
                raise ValueError(f"Expected list at '{key}' in '{expr}', got {type(seq).__name__}")
            return [_walk(item, tail) for item in seq]
        if not isinstance(curr, dict) or head not in curr:
            raise KeyError(f"Missing key '{head}' while evaluating '{expr}'")
        return _walk(curr[head], tail)

    val = _walk(payload, [p for p in path_str.split(".") if p])
    if pipe_op is None:
        return val
    if pipe_op == "len":
        return len(val)
    raise ValueError(f"Unsupported record pipe operator '{pipe_op}' in '{expr}'")


def extract_canonical_register_snapshot(db_path: Path) -> Dict[str, Any]:
    """
    Extracts a deterministic, ID-free canonical register snapshot from `db_path`:
      - Accounts sorted by `(name, account_type, owner)` with cash balance and positions
        (`ticker`, `shares`, `cost_basis_total`, `avg_cost_per_share`; zero market values).
      - All register rows (active and superseded) keyed as `<Account Name>#<NNN>` (1-based ordinal).
      - Splits and transfer links referencing counterpart account names and row keys (never raw DB IDs).
    """
    ledgers = compute_account_ledgers(db_path=db_path)
    acct_rows = list_accounts(db_path=db_path)
    ledger_by_id: Dict[int, Dict[str, Any]] = {
        int(a["id"]): a for a in ledgers["accounts"]
    }
    acct_id_to_name: Dict[int, str] = {
        int(a["id"]): str(a["name"]) for a in acct_rows
    }

    with get_db_connection(db_path=db_path, write=False) as conn:
        raw_txs = conn.execute(
            """
            SELECT
                id, account_id, posted_date, payee, amount, tx_type, category,
                ticker, shares_delta, price_per_share, fee, cost_basis_delta,
                entry_source, reconciled, reconcile_status, superseded_by_tx_id, reconcile_bridge_window,
                transfer_account_id, transfer_tx_id,
                fingerprint, raw_statement_fingerprint, raw_statement_amount
            FROM transactions
            """
        ).fetchall()
        raw_splits = conn.execute(
            """
            SELECT
                id, transaction_id, split_order, amount, category, memo,
                transfer_account_id, transfer_tx_id
            FROM transaction_splits
            ORDER BY transaction_id ASC, split_order ASC, id ASC
            """
        ).fetchall()

    splits_by_tx_id: Dict[int, List[Any]] = {}
    for sp in raw_splits:
        splits_by_tx_id.setdefault(int(sp["transaction_id"]), []).append(sp)

    txs_by_acct_id: Dict[int, List[Any]] = {}
    for tx in raw_txs:
        txs_by_acct_id.setdefault(int(tx["account_id"]), []).append(tx)

    sorted_accts = sorted(
        acct_rows,
        key=lambda a: (str(a["name"]), str(a["account_type"]), str(a["owner"]), int(a["id"])),
    )

    tx_id_to_row_key: Dict[int, str] = {}
    ordered_txs_by_acct_id: Dict[int, List[Tuple[str, Any]]] = {}
    for acct in sorted_accts:
        aid = int(acct["id"])
        aname = str(acct["name"])
        acct_txs = sorted(
            txs_by_acct_id.get(aid, []),
            key=lambda r: (
                str(r["posted_date"] or ""),
                str(r["tx_type"] or ""),
                round(float(r["amount"] or 0.0), 2),
                str(r["ticker"] or ""),
                round(float(r["shares_delta"] or 0.0), 6),
                str(r["payee"] or ""),
                str(r["entry_source"] or ""),
                str(r["reconcile_status"] or ""),
                str(r["fingerprint"] or ""),
                int(r["id"]),
            ),
        )
        keyed_list: List[Tuple[str, Any]] = []
        for idx, r in enumerate(acct_txs, start=1):
            rkey = f"{aname}#{idx:03d}"
            tx_id_to_row_key[int(r["id"])] = rkey
            keyed_list.append((rkey, r))
        ordered_txs_by_acct_id[aid] = keyed_list

    out_accounts: List[Dict[str, Any]] = []
    out_rows: List[Dict[str, Any]] = []

    for acct in sorted_accts:
        aid = int(acct["id"])
        aname = str(acct["name"])
        led = ledger_by_id[aid]
        positions = [
            {
                "ticker": str(p["ticker"]),
                "shares": round(float(p["shares"]), 6),
                "cost_basis_total": round(float(p["cost_basis_total"]), 2),
                "avg_cost_per_share": round(float(p["avg_cost_per_share"]), 4),
            }
            for p in sorted(led.get("positions") or [], key=lambda x: str(x["ticker"]))
        ]
        dl_bal = acct.get("last_download_ledger_bal")
        out_accounts.append(
            {
                "name": aname,
                "account_type": str(acct["account_type"]),
                "owner": str(acct["owner"]),
                "is_closed": bool(acct.get("is_closed", False)),
                "cash_balance": round(float(led["cash_balance"]), 2),
                "last_reconciled_date": str(acct.get("last_reconciled_date") or ""),
                "last_download_ledger_bal": round(float(dl_bal), 2) if dl_bal is not None else None,
                "positions": positions,
            }
        )

        for rkey, r in ordered_txs_by_acct_id[aid]:
            tid = int(r["id"])
            t_acct_id = r["transfer_account_id"]
            t_tx_id = r["transfer_tx_id"]
            transfer_link = (
                {
                    "counterpart_account": acct_id_to_name[int(t_acct_id)] if t_acct_id is not None else None,
                    "counterpart_row_key": tx_id_to_row_key[int(t_tx_id)] if t_tx_id is not None else None,
                }
                if (t_acct_id is not None or t_tx_id is not None)
                else None
            )
            split_items: List[Dict[str, Any]] = []
            for sp in splits_by_tx_id.get(tid, []):
                sp_aid = sp["transfer_account_id"]
                sp_tid = sp["transfer_tx_id"]
                split_items.append(
                    {
                        "category": str(sp["category"] or ""),
                        "amount": round(float(sp["amount"] or 0.0), 2),
                        "memo": str(sp["memo"] or ""),
                        "transfer_counterpart_account": (
                            acct_id_to_name[int(sp_aid)] if sp_aid is not None else None
                        ),
                        "transfer_counterpart_row_key": (
                            tx_id_to_row_key[int(sp_tid)] if sp_tid is not None else None
                        ),
                    }
                )

            cb_delta = r["cost_basis_delta"]
            raw_stmt_amt = r["raw_statement_amount"]
            out_rows.append(
                {
                    "row_key": rkey,
                    "account": aname,
                    "posted_date": str(r["posted_date"]),
                    "payee": str(r["payee"] or ""),
                    "amount": round(float(r["amount"] or 0.0), 2),
                    "tx_type": str(r["tx_type"] or ""),
                    "category": str(r["category"] or ""),
                    "ticker": str(r["ticker"] or ""),
                    "shares_delta": round(float(r["shares_delta"] or 0.0), 6),
                    "price_per_share": round(float(r["price_per_share"] or 0.0), 6),
                    "fee": round(float(r["fee"] or 0.0), 2),
                    "cost_basis_delta": round(float(cb_delta), 2) if cb_delta is not None else None,
                    "entry_source": str(r["entry_source"] or ""),
                    "reconciled": bool(r["reconciled"]),
                    "reconcile_status": str(r["reconcile_status"] or ""),
                    "superseded_by_row_key": (
                        tx_id_to_row_key[int(r["superseded_by_tx_id"])]
                        if r["superseded_by_tx_id"] is not None
                        else None
                    ),
                    "reconcile_bridge_window": str(r["reconcile_bridge_window"] or ""),
                    "fingerprint": str(r["fingerprint"] or ""),
                    "raw_statement_fingerprint": (
                        str(r["raw_statement_fingerprint"])
                        if r["raw_statement_fingerprint"] is not None
                        else None
                    ),
                    "raw_statement_amount": (
                        round(float(raw_stmt_amt), 2) if raw_stmt_amt is not None else None
                    ),
                    "transfer_link": transfer_link,
                    "splits": split_items,
                }
            )

    return {
        "accounts": out_accounts,
        "rows": out_rows,
    }


def load_all_register_scenario_specs() -> List[Tuple[str, str, Path, Dict[str, Any]]]:
    """Returns `(suite_kind, scenario_id, fixture_dir, scenario_spec)` in deterministic order."""
    out: List[Tuple[str, str, Path, Dict[str, Any]]] = []
    for suite_kind, base_dir in (("institutions", INSTITUTIONS_DIR), ("burndown", BURNDOWN_DIR)):
        doc = json.loads((base_dir / "scenarios.json").read_text(encoding="utf-8"))
        for scen_id, spec in doc["scenarios"].items():
            out.append((suite_kind, scen_id, base_dir, spec))
    return out


def run_register_scenario(
    suite_kind: str,
    scenario_id: str,
    fixture_dir: Path,
    spec: Dict[str, Any],
    work_dir: Path,
) -> Dict[str, Any]:
    """
    Executes a scenario step list against a fresh SQLite DB in `work_dir` with offline EOD prices
    loaded and returns `{scenario_id, suite, covers, step_results, intermediate_snapshots, final_register}`.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / f"{scenario_id}.db"
    env_map = {
        "EBENEZER_DATA_DIR": str(work_dir),
        "EBENEZER_DB_PATH": str(db_path),
        "EBENEZER_SNAPSHOT_PATH": str(work_dir / "snap.json"),
        "EBENEZER_OFFLINE_MARKET_DATA": "1",
        "EBENEZER_OFFLINE_EOD_PATH": str(OFFLINE_EOD_FIXTURE),
        "EBENEZER_DISABLE_BACKGROUND_POLLING": "1",
        "FRED_API_KEY": None,
    }

    step_results: List[Dict[str, Any]] = []
    intermediate_snapshots: List[Dict[str, Any]] = []
    accts_by_name: Dict[str, int] = {}
    tx_refs: Dict[str, int] = {}

    def _refresh_acct_map() -> None:
        accts_by_name.clear()
        for a in list_accounts(db_path=db_path):
            accts_by_name[str(a["name"])] = int(a["id"])

    clone_seeded_template_db(db_path)
    with isolated_env(env_map), deterministic_utc_clock():
        for idx, step in enumerate(spec["steps"]):
            op = str(step["op"])
            label = str(step.get("label") or op)
            entry: Dict[str, Any] = {"step_index": idx, "op": op, "label": label}

            if op == "snapshot":
                intermediate_snapshots.append(
                    {
                        "step_index": idx,
                        "label": label,
                        "register": extract_canonical_register_snapshot(db_path),
                    }
                )
                step_results.append(entry)
                continue

            try:
                if op == "create_account":
                    created = create_account(
                        step["name"],
                        step["account_type"],
                        owner=step.get("owner", "person_1"),
                        db_path=db_path,
                    )
                    accts_by_name[str(created["name"])] = int(created["id"])
                    entry["account"] = str(created["name"])
                elif op == "opening_setup":
                    aid = accts_by_name[step["account"]]
                    res = set_account_opening_setup(
                        aid,
                        as_of_date=step["as_of_date"],
                        opening_cash_balance=float(step.get("opening_cash_balance", 0.0)),
                        opening_positions=list(step.get("opening_positions", [])),
                        db_path=db_path,
                    )
                    entry["anchor_date"] = str(res.get("anchor_date") or "")
                elif op == "import_csv":
                    aid = accts_by_name[step["account"]]
                    csv_text = (fixture_dir / step["file"]).read_text(encoding="utf-8")
                    res = import_csv_transactions(
                        aid,
                        csv_text,
                        column_mapping=step.get("column_mapping"),
                        db_path=db_path,
                    )
                    entry["imported"] = int(res.get("imported_count", 0))
                    entry["skipped"] = int(res.get("deduplicated_count", 0))
                    entry["matched_transfers"] = int(res.get("matched_transfers", 0))
                    entry["preamble_rows_skipped"] = int(res.get("preamble_rows_skipped", 0))
                    entry["warnings"] = list(res.get("warnings") or [])
                    entry["errors"] = []
                elif op == "import_ofx":
                    aid = accts_by_name[step["account"]]
                    ofx_text = (fixture_dir / step["file"]).read_text(encoding="utf-8")
                    res = import_ofx_transactions(aid, ofx_text, db_path=db_path)
                    entry["imported"] = int(res.get("imported_count", 0))
                    entry["skipped"] = int(res.get("deduplicated_count", 0))
                    entry["matched_transfers"] = int(res.get("matched_transfers", 0))
                    entry["errors"] = []
                elif op == "parse_ofx":
                    ofx_text = (fixture_dir / step["file"]).read_text(encoding="utf-8")
                    ofx_batch, _ofx_meta = build_ofx_canonical_batch(ofx_text)
                    entry["parsed_count"] = len(ofx_batch.rows)
                    entry["errors"] = []
                elif op == "import_quicken":
                    qk_text = (fixture_dir / step["file"]).read_text(encoding="utf-8")
                    backup_dict = convert_quicken_to_backup_dict(qk_text)
                    counts = import_backup_dict(backup_dict, db_path=db_path, import_mode="replace")
                    market_data.seed_offline_market_data_if_available(db_path=db_path)
                    _refresh_acct_map()
                    entry["imported_accounts"] = int(counts.get("accounts", 0))
                    entry["imported"] = int(counts.get("transactions", 0))
                    entry["imported_splits"] = int(counts.get("transaction_splits", 0))
                    entry["skipped"] = 0
                    entry["errors"] = []
                elif op == "import_moneydance":
                    md_data = json.loads((fixture_dir / step["file"]).read_text(encoding="utf-8"))
                    include_inactive = bool(step.get("include_inactive", False))
                    preview = preview_backup_import_dict(md_data)
                    backup_dict = convert_moneydance_to_backup_dict(
                        md_data, include_inactive=include_inactive
                    )
                    counts = import_backup_dict(backup_dict, db_path=db_path, import_mode="replace")
                    market_data.seed_offline_market_data_if_available(db_path=db_path)
                    _refresh_acct_map()
                    entry["include_inactive"] = include_inactive
                    entry["preview_accounts"] = [
                        {
                            "name": str(pa["name"]),
                            "inferred_type": str(pa["inferred_type"]),
                            "is_inactive": bool(pa["is_inactive"]),
                            "is_hidden": bool(pa["is_hidden"]),
                            "default_selected": bool(pa["default_selected"]),
                            "default_is_closed": bool(pa["default_is_closed"]),
                        }
                        for pa in preview.get("accounts", [])
                    ]
                    entry["imported_accounts"] = int(counts.get("accounts", 0))
                    entry["imported"] = int(counts.get("transactions", 0))
                    entry["imported_splits"] = int(counts.get("transaction_splits", 0))
                    entry["skipped"] = 0
                    entry["errors"] = []
                elif op == "enable_simplefin":
                    update_user_profile({"enable_simplefin": True}, db_path=db_path)
                elif op == "sync_simplefin":
                    sf_doc = json.loads((fixture_dir / step["file"]).read_text(encoding="utf-8"))
                    resp_body = sf_doc["responses"][step["response"]]
                    mappings = {
                        str(sf_id): accts_by_name[str(acct_name)]
                        for sf_id, acct_name in step["mappings"].items()
                    }
                    orig_client = httpx.Client
                    transport = httpx.MockTransport(
                        lambda _req, b=resp_body: httpx.Response(200, json=b)
                    )
                    public_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
                    with (
                        patch("socket.getaddrinfo", return_value=public_dns),
                        patch(
                            "httpx.Client",
                            lambda *a, t=transport, **kw: orig_client(
                                transport=t, follow_redirects=False
                            ),
                        ),
                    ):
                        res = sync_simplefin_transactions(
                            access_url="https://user:pass@bridge.simplefin.org/simplefin",
                            account_mappings=mappings,
                            db_path=db_path,
                        )
                    entry["imported"] = int(res.get("imported_count", 0))
                    entry["skipped"] = int(res.get("deduplicated_count", 0))
                    entry["matched_transfers"] = int(res.get("matched_transfers", 0))
                    entry["errors"] = []
                elif op == "preview_reconcile":
                    aid = accts_by_name[step["account"]]
                    res = preview_account_reconcile(
                        aid,
                        as_of_date=step.get("as_of_date"),
                        target_cash_balance=step.get("target_cash_balance"),
                        target_positions=step.get("target_positions"),
                        db_path=db_path,
                    )
                    if "record" in step:
                        entry["recorded"] = {
                            rk: eval_record_expr(res, rexpr)
                            for rk, rexpr in step["record"].items()
                        }
                elif op == "reconcile":
                    aid = accts_by_name[step["account"]]
                    res = reconcile_account(
                        aid,
                        as_of_date=step["as_of_date"],
                        target_cash_balance=float(step["target_cash_balance"]),
                        target_positions=step.get("target_positions"),
                        db_path=db_path,
                    )
                    entry["reconciled_date"] = str(step["as_of_date"])
                    if "record" in step:
                        entry["recorded"] = {
                            rk: eval_record_expr(res, rexpr)
                            for rk, rexpr in step["record"].items()
                        }
                elif op == "create_transaction":
                    aid = accts_by_name[step["account"]]
                    tx = create_transaction(
                        aid,
                        step["posted_date"],
                        step["payee"],
                        float(step.get("amount", 0.0)),
                        tx_type=step.get("tx_type"),
                        category=step.get("category"),
                        ticker=step.get("ticker"),
                        shares_delta=step.get("shares_delta"),
                        price_per_share=step.get("price_per_share"),
                        db_path=db_path,
                    )
                    if "as" in step:
                        tx_refs[str(step["as"])] = int(tx["id"])
                elif op == "restore":
                    restore_transaction(tx_refs[str(step["ref"])], db_path=db_path)
                elif op == "upsert_payee_rule":
                    upsert_payee_rule(
                        step["payee"],
                        step["category"],
                        normalized_payee=step.get("normalized_payee"),
                        db_path=db_path,
                    )
                elif op == "search":
                    aid = accts_by_name[step["account"]]
                    q_res = query_transactions(
                        account_id=aid,
                        search=step["search"],
                        db_path=db_path,
                    )
                    entry["total_count"] = int(q_res["total_count"])
                    entry["matched_payees"] = [str(r["payee"]) for r in q_res["transactions"]]
                elif op == "match_payee_rule":
                    matched = match_payee_rule(step["payee"], list_payee_rules(db_path=db_path))
                    entry["matched_rule"] = (
                        {
                            "category": str(matched["category"]),
                            "normalized_payee": str(matched.get("normalized_payee") or ""),
                        }
                        if matched is not None
                        else None
                    )
                else:
                    raise ValueError(f"Unsupported scenario op '{op}' in {scenario_id}")
            except (CSVValidationError, SimpleFINError, ValueError) as exc:
                entry["imported"] = 0
                entry["skipped"] = 0
                entry["error_type"] = type(exc).__name__
                if isinstance(exc, CSVValidationError) and exc.line_errors:
                    entry["errors"] = [
                        {"line": int(le.get("line", 0)), "message": str(le.get("message") or "")}
                        for le in exc.line_errors
                    ]
                else:
                    entry["errors"] = [str(exc)]

            step_results.append(entry)

        final_register = extract_canonical_register_snapshot(db_path)

    return {
        "scenario_id": scenario_id,
        "suite": suite_kind,
        "covers": list(spec.get("covers") or []),
        "step_results": step_results,
        "intermediate_snapshots": intermediate_snapshots,
        "final_register": final_register,
    }


def run_t3_outcomes_suite(work_dir: Path) -> Dict[str, Any]:
    """
    Runs Track-3 (`T3-01`..`T3-05`) network, proxy-header, SimpleFIN malformed-body, and FRED
    non-finite yield step matrices in an isolated `work_dir` and returns deterministic outcomes.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    demo_dict = json.loads(
        (REPO_ROOT / "ebenezer" / "data" / "samples" / "demo_data.json").read_text(encoding="utf-8")
    )

    # 1. T3-01 & T3-03: Offline gaierror, HTTP 429, HTTP 404, and preserved empty last_market_poll_at
    net_dir = work_dir / "t3_net"
    net_dir.mkdir(parents=True, exist_ok=True)
    t3_01_03_steps: List[Dict[str, Any]] = []
    with isolated_env(
        {
            "EBENEZER_DATA_DIR": str(net_dir),
            "EBENEZER_SNAPSHOT_PATH": str(net_dir / "snap.json"),
            "EBENEZER_DB_PATH": None,
            "EBENEZER_OFFLINE_EOD_PATH": None,
            "EBENEZER_OFFLINE_MARKET_DATA": "0",
            "EBENEZER_DISABLE_BACKGROUND_POLLING": "1",
            "FRED_API_KEY": None,
        }
    ):
        market_data.reset_yahoo_rate_limit_state()
        with TestClient(app, raise_server_exceptions=False) as client:
            with (
                patch.object(market_data, "_get_yahoo_session") as mock_sess,
                patch.object(time, "sleep", lambda _s: None),
            ):
                mock_sess.return_value.get.side_effect = socket.gaierror(
                    -2, "Name or service not known"
                )
                r_demo = client.post("/api/datafiles/load-demo", json={"sample_name": "demo_data"})
                dash_demo = client.get("/api/dashboard").json()
                t3_01_03_steps.append(
                    {
                        "step": "load_demo_under_gaierror",
                        "status_code": r_demo.status_code,
                        "yahoo_unreachable": market_data.is_yahoo_unreachable(),
                        "requires_initial_eod_sync": bool(
                            dash_demo["market_price_freshness"]["requires_initial_eod_sync"]
                        ),
                    }
                )

                r_bkp = client.post(
                    "/api/backup/import",
                    json={
                        "payload": demo_dict,
                        "import_mode": "new_file",
                        "new_datafile_name": "Offline Copy",
                    },
                )
                t3_01_03_steps.append(
                    {
                        "step": "backup_import_while_unreachable",
                        "status_code": r_bkp.status_code,
                    }
                )

                r_ref = client.post("/api/market-data/refresh")
                ref_body = r_ref.json()
                t3_01_03_steps.append(
                    {
                        "step": "market_refresh_while_unreachable",
                        "status_code": r_ref.status_code,
                        "refreshed": bool(ref_body["refreshed"]),
                        "last_market_poll_at": str(ref_body["last_market_poll_at"]),
                    }
                )

                r_poll = client.post("/api/poll/trigger?poll_type=market")
                t3_01_03_steps.append(
                    {
                        "step": "poll_trigger_market_while_unreachable",
                        "status_code": r_poll.status_code,
                        "last_market_poll_at": str(r_poll.json()["last_market_poll_at"]),
                    }
                )

            # Mid-seed HTTP 429 rate-limit circuit breaker
            market_data.reset_yahoo_rate_limit_state()

            class _Resp429:
                status_code = 429
                headers: Dict[str, str] = {"Retry-After": "30"}

            with (
                patch.object(market_data, "_get_yahoo_session") as mock_429,
                patch.object(time, "sleep", lambda _s: None),
            ):
                mock_429.return_value.get.return_value = _Resp429()
                r_429 = client.post(
                    "/api/backup/import",
                    json={
                        "payload": demo_dict,
                        "import_mode": "new_file",
                        "new_datafile_name": "Rate Limited Copy",
                    },
                )
                t3_01_03_steps.append(
                    {
                        "step": "backup_import_under_429",
                        "status_code": r_429.status_code,
                        "yahoo_rate_limited": market_data.is_yahoo_rate_limited(),
                    }
                )

            # HTTP 404 invalid ticker rejection
            market_data.reset_yahoo_rate_limit_state()

            class _Resp404:
                status_code = 404
                headers: Dict[str, str] = {}

            bad_bkp = json.loads(json.dumps(demo_dict))
            bad_bkp["tables"]["user_profile"][0]["tracked_market_tickers"] = "FAKETKR404"
            with (
                patch.object(market_data, "_get_yahoo_session") as mock_404,
                patch.object(time, "sleep", lambda _s: None),
            ):
                mock_404.return_value.get.return_value = _Resp404()
                r_404 = client.post(
                    "/api/backup/import",
                    json={
                        "payload": bad_bkp,
                        "import_mode": "new_file",
                        "new_datafile_name": "Bad Ticker",
                    },
                )
                t3_01_03_steps.append(
                    {
                        "step": "backup_import_invalid_ticker_404",
                        "status_code": r_404.status_code,
                        "mentions_invalid_ticker": "FAKETKR404" in r_404.text,
                    }
                )
        market_data.reset_yahoo_rate_limit_state()

    # 2. T3-02: Proxy-header trust matrix
    proxy_dir = work_dir / "t3_proxy"
    proxy_dir.mkdir(parents=True, exist_ok=True)
    proxy_db = proxy_dir / "proxy.db"
    t3_02_matrix: List[Dict[str, Any]] = []

    async def _ok_next(_req: Request) -> Response:
        return Response(content="ok", status_code=200)

    with isolated_env(
        {
            "EBENEZER_DATA_DIR": str(proxy_dir),
            "EBENEZER_DB_PATH": str(proxy_db),
            "EBENEZER_SNAPSHOT_PATH": str(proxy_dir / "snap.json"),
            "EBENEZER_OFFLINE_MARKET_DATA": "1",
            "EBENEZER_OFFLINE_EOD_PATH": str(OFFLINE_EOD_FIXTURE),
            "EBENEZER_DISABLE_BACKGROUND_POLLING": "1",
        }
    ):
        database.init_database(proxy_db)
        for trust_label, trust_val in (
            ("unset", None),
            ("zero", "0"),
            ("one", "1"),
            ("true", "true"),
            ("yes", "yes"),
        ):
            with isolated_env({"EBENEZER_TRUST_PROXY_HEADERS": trust_val}):
                loopback_scope = {
                    "type": "http",
                    "method": "GET",
                    "scheme": "http",
                    "path": "/",
                    "query_string": b"",
                    "server": ("127.0.0.1", 8080),
                    "headers": [
                        (b"host", b"ebenezer.local"),
                        (b"x-forwarded-proto", b"https"),
                    ],
                }
                r_lb = asyncio.run(apply_security_headers(Request(loopback_scope), _ok_next))

                spoof_scope = {
                    "type": "http",
                    "method": "PATCH",
                    "scheme": "https",
                    "path": "/api/profile",
                    "query_string": b"",
                    "server": ("127.0.0.1", 8080),
                    "headers": [
                        (b"host", b"127.0.0.1:8080"),
                        (b"origin", b"https://127.0.0.1:8080"),
                        (b"x-forwarded-proto", b"https"),
                    ],
                }
                r_sp = asyncio.run(apply_security_headers(Request(spoof_scope), _ok_next))

                with TestClient(app, base_url="http://192.168.1.50:8080") as lan_client:
                    if trust_val in ("1", "true", "yes"):
                        lan_passcode, _, _ = get_network_access_credentials_record()
                        r_unlock = lan_client.post(
                            "/api/auth/unlock",
                            json={"passcode": lan_passcode},
                            headers={
                                "Origin": "https://192.168.1.50:8080",
                                "Host": "192.168.1.50:8080",
                                "X-Forwarded-Proto": "https",
                            },
                        )
                        assert r_unlock.status_code == 200
                        lan_tok = r_unlock.cookies.get("eb_access_session")
                        assert lan_tok
                        lan_client.headers["Cookie"] = f"eb_access_session={lan_tok}"
                    r_lan = lan_client.get(
                        "/api/state/revision",
                        headers={"Host": "192.168.1.50:8080", "X-Forwarded-Proto": "https"},
                    )
                    has_coop = "cross-origin-opener-policy" in {
                        k.lower() for k in r_lan.headers.keys()
                    }
                    r_patch_fwd = lan_client.patch(
                        "/api/profile",
                        json={"person_1_name": "ProxyCheck"},
                        headers={
                            "Origin": "https://ebenezer.local:443",
                            "Host": "ebenezer.local",
                            "X-Forwarded-Proto": "https",
                            "Sec-Fetch-Site": "none",
                        },
                    )
                t3_02_matrix.append(
                    {
                        "trust_flag": trust_label,
                        "loopback_proxied_host_status": r_lb.status_code,
                        "spoofed_https_patch_status": r_sp.status_code,
                        "lan_revision_status": r_lan.status_code,
                        "lan_has_coop_header": has_coop,
                        "proxied_origin_patch_status": r_patch_fwd.status_code,
                    }
                )

    # 3. T3-04 & T3-05: Malformed SimpleFIN bodies & FRED non-finite observations
    sf_dir = work_dir / "t3_sf_fred"
    sf_dir.mkdir(parents=True, exist_ok=True)
    sf_db = sf_dir / "sf.db"
    t3_04_cases: List[Dict[str, Any]] = []
    with isolated_env(
        {
            "EBENEZER_DATA_DIR": str(sf_dir),
            "EBENEZER_DB_PATH": str(sf_db),
            "EBENEZER_SNAPSHOT_PATH": str(sf_dir / "snap.json"),
            "EBENEZER_OFFLINE_MARKET_DATA": "1",
            "EBENEZER_OFFLINE_EOD_PATH": str(OFFLINE_EOD_FIXTURE),
            "EBENEZER_DISABLE_BACKGROUND_POLLING": "1",
        }
    ):
        database.init_database(sf_db)
        database.update_user_profile({"enable_simplefin": True}, db_path=sf_db)
        acct = database.create_account("Checking", "checking", db_path=sf_db)
        public_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        access_url = "https://user:pass@bridge.simplefin.org/simplefin"
        orig_client = httpx.Client

        with TestClient(app, raise_server_exceptions=False) as client:
            for case_id, route, req_json, body_txt in (
                (
                    "accounts_null_preview",
                    "/api/transactions/preview-simplefin",
                    {"setup_token": access_url},
                    '{"accounts": null}',
                ),
                (
                    "json_array_preview",
                    "/api/transactions/preview-simplefin",
                    {"setup_token": access_url},
                    "[]",
                ),
                (
                    "html_502_import",
                    "/api/transactions/import-simplefin",
                    {"account_id": acct["id"], "access_url": access_url},
                    "<html>502 Bad Gateway</html>",
                ),
            ):
                tr = httpx.MockTransport(lambda _req, b=body_txt: httpx.Response(200, text=b))
                with (
                    patch("socket.getaddrinfo", return_value=public_dns),
                    patch(
                        "httpx.Client",
                        lambda *a, t=tr, **kw: orig_client(transport=t, follow_redirects=False),
                    ),
                ):
                    r_sf = client.post(route, json=req_json)
                detail = str(r_sf.json().get("detail") or "") if r_sf.status_code != 200 else ""
                err_class = (
                    "none"
                    if r_sf.status_code == 200
                    else ("non_json" if "non-JSON" in detail else "schema_validation")
                )
                t3_04_cases.append(
                    {
                        "case": case_id,
                        "status_code": r_sf.status_code,
                        "error_class": err_class,
                        "leaks_expecting_value": "Expecting value" in r_sf.text,
                    }
                )

        # T3-05: Non-finite ^IRX yield observations (Infinity / NaN)
        import pandas as _pd

        market_data.reset_yahoo_rate_limit_state()
        saved_fred_cache = market_data._FRED_CACHE
        saved_fred_ts = market_data._FRED_LAST_FETCH_TIME
        try:
            market_data._FRED_CACHE = None
            market_data._FRED_LAST_FETCH_TIME = 0.0
            with database.get_db_connection(db_path=sf_db, write=True) as conn:
                conn.execute("DELETE FROM market_prices WHERE ticker = 'SPY'")
                conn.execute(
                    "INSERT OR REPLACE INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source) "
                    "VALUES ('SPY', '2025-11-25', 600.0, 601.0, 601.0, 0.04, 'eod')"
                )

            def _mock_irx_nonfinite(ticker: str, min_days: int = 0, period1: int = 0):
                assert ticker == "^IRX"
                return _pd.DataFrame(
                    {
                        market_data.ColumnNames.DATE: _pd.to_datetime(
                            ["2025-10-01", "2025-11-01", "2025-11-15"]
                        ),
                        market_data.ColumnNames.CLOSE: [4.25, float("inf"), float("nan")],
                        market_data.ColumnNames.ADJ_CLOSE: [4.25, float("inf"), float("nan")],
                    }
                )

            with isolated_env({"EBENEZER_OFFLINE_MARKET_DATA": "0", "EBENEZER_OFFLINE_EOD_PATH": None}):
                with patch.object(market_data, "download_ticker_data", _mock_irx_nonfinite):
                    with TestClient(app, raise_server_exceptions=False) as client:
                        r_eod = client.get("/api/market-feed/eod?tickers=SPY")
                        eod_status = r_eod.status_code
            fred_cache_now = dict(market_data._FRED_CACHE or {})
            t3_05_outcome = {
                "eod_status_code": eod_status,
                "all_cached_values_finite": all(math.isfinite(v) for v in fred_cache_now.values()),
                "oct_2025_rate": round(float(fred_cache_now["2025-10"]), 6),
                "nov_2025_present": "2025-11" in fred_cache_now,
                "lookup_fallback_finite": math.isfinite(
                    market_data.lookup_rf_rate(
                        "2025-11-25", {"2025-11": float("nan")}, float("inf")
                    )
                ),
            }
        finally:
            market_data._FRED_CACHE = saved_fred_cache
            market_data._FRED_LAST_FETCH_TIME = saved_fred_ts
            market_data.reset_yahoo_rate_limit_state()

    return {
        "t3_01_and_t3_03": t3_01_03_steps,
        "t3_02_proxy_matrix": t3_02_matrix,
        "t3_04_simplefin_malformed": t3_04_cases,
        "t3_05_fred_nonfinite": t3_05_outcome,
    }


def format_snapshot_diff(
    expected: Any,
    actual: Any,
    path: str = "$",
    *,
    max_diffs: int = 40,
) -> List[str]:
    """Produces readable per-field diff lines between `expected` and `actual` JSON structures."""
    diffs: List[str] = []

    def _cmp(exp: Any, act: Any, cur_path: str) -> None:
        if len(diffs) >= max_diffs:
            return
        if type(exp) is not type(act):
            if isinstance(exp, (int, float)) and not isinstance(exp, bool) and isinstance(act, (int, float)) and not isinstance(act, bool):
                if abs(float(exp) - float(act)) > 1e-6:
                    diffs.append(f"{cur_path}: expected {exp!r}, got {act!r}")
                return
            diffs.append(
                f"{cur_path}: type mismatch expected {type(exp).__name__} ({exp!r}), got {type(act).__name__} ({act!r})"
            )
            return
        if isinstance(exp, dict):
            exp_keys = set(exp.keys())
            act_keys = set(act.keys())
            for missing_k in sorted(exp_keys - act_keys):
                if len(diffs) < max_diffs:
                    diffs.append(f"{cur_path}.{missing_k}: missing key (expected {exp[missing_k]!r})")
            for extra_k in sorted(act_keys - exp_keys):
                if len(diffs) < max_diffs:
                    diffs.append(f"{cur_path}.{extra_k}: unexpected key ({act[extra_k]!r})")
            for k in sorted(exp_keys & act_keys):
                _cmp(exp[k], act[k], f"{cur_path}.{k}")
            return
        if isinstance(exp, list):
            if len(exp) != len(act):
                diffs.append(f"{cur_path}: list length expected {len(exp)}, got {len(act)}")
            for i in range(min(len(exp), len(act))):
                _cmp(exp[i], act[i], f"{cur_path}[{i}]")
            return
        if isinstance(exp, float):
            if abs(exp - act) > 1e-6:
                diffs.append(f"{cur_path}: expected {exp!r}, got {act!r}")
            return
        if exp != act:
            diffs.append(f"{cur_path}: expected {exp!r}, got {act!r}")

    _cmp(expected, actual, path)
    return diffs
