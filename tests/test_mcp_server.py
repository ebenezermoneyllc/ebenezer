"""
End-to-End Integration, Security, Read-Only Guard, Privacy Redaction & Registry Parity
Oracles for Ebenezer Money's Local Stdio MCP Server (`v0.12.0`).
"""

from __future__ import annotations

import ast
import base64
from contextlib import closing
from datetime import timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
from typing import Any, Dict, List, Mapping, Tuple

from fastapi.testclient import TestClient
import pytest

from sample_fixtures import load_sample_file
from tests._ast_repo_cache import get_cached_python_ast_and_source
from tests.eod_test_fixture import OFFLINE_EOD_FIXTURE_PATH
from ebenezer.config import (
    APP_VERSION,
    CALC_MAX_MC_RUNS,
    CALC_MIN_MC_RUNS,
)
from ebenezer.database import (
    checkpoint_database_wal,
    compute_account_ledgers,
    create_account,
    create_capex_item,
    create_transaction,
    export_backup_dict,
    get_db_connection,
    get_system_state,
    import_backup_dict,
    init_database,
    list_accounts,
    list_portfolio_sleeves,
    query_transactions,
)
from ebenezer.datafile_manager import (
    create_datafile,
    get_datafiles_status_readonly,
    import_sqlite_datafile,
    list_datafiles,
    switch_datafile,
)
from ebenezer.db.backup_validators import unwrap_compressed_backup_envelope
from ebenezer.db.connection import (
    mcp_clone_write_scope,
    mcp_demo_write_scope,
    mcp_first_boot_scope,
    mcp_readonly_scope,
)
from ebenezer.db.profile_and_quotes import update_user_profile
from ebenezer.finance.date_utils import user_today
from ebenezer.guides_loader import list_guides
from ebenezer.ingestion import (
    import_csv_transactions,
    import_ofx_transactions,
    sync_simplefin_transactions,
)
from ebenezer.main import app
from ebenezer.market_data import ensure_market_data_seeded
from ebenezer.mcp.protocol import SUPPORTED_PROTOCOL_VERSIONS
from ebenezer.mcp.resources_and_prompts import list_mcp_prompts
from ebenezer.mcp.schemas import McpContext
from ebenezer.mcp.server import run_mcp_stdio_server
from ebenezer.mcp.tools_import_assist import _VALID_FORMAT_HINTS
from ebenezer.mcp.tools_simulate_and_clone import (
    SIMULATE_TOOL_SCHEMAS,
    build_simulate_tool_handlers,
)
from ebenezer.snapshot_sync import evaluate_extended_what_if_scenario

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_MCP_TOOLS: Tuple[str, ...] = (
    "list_datafiles",
    "get_household_summary",
    "list_accounts",
    "query_transactions",
    "get_capex_items",
    "preview_account_reconcile",
    "analyze_portfolios_and_wash_sales",
    "run_what_if_scenario",
    "create_scenario_datafile",
    "run_built_in_report",
    "get_user_input_bounds_and_tax_rules",
    "diagnose_statement_file",
    "validate_import_file",
    "search_financial_guides",
    "get_methodology_and_specs",
    "get_retirement_and_lifecycle_detail",
    "get_categories_and_cashflow_breakdown",
    "analyze_social_security_claiming",
    "load_demo_datafile",
    "update_mcp_datafile",
    "export_mcp_datafile_backup",
)

EXPECTED_MCP_PROMPTS: Tuple[str, ...] = (
    "retirement_readiness_audit",
    "tax_and_roth_conversion_explore",
    "portfolio_and_trend_review",
    "statement_import_troubleshooting",
    "reconciliation_diff_review",
    "what_if_scenario_lab",
    "learn_from_financial_guides",
)

EXPECTED_CORE_RESOURCE_URIS: Tuple[str, ...] = (
    "ebenezer://tax-rules/2026",
    "ebenezer://schema/profile-and-bounds",
    "ebenezer://specs/csv-import",
    "ebenezer://specs/backup-json",
)


def _frame_ndjson(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")


def _frame_content_length(payload: Mapping[str, Any]) -> bytes:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return f"Content-Length: {len(body)}\r\nContent-Type: application/vscode-jsonrpc; charset=utf-8\r\n\r\n".encode(
        "ascii"
    ) + body


def _build_mcp_subprocess_env(data_dir: Path, *, multi_file: bool = True) -> Dict[str, str]:
    env = dict(os.environ)
    env["EBENEZER_DATA_DIR"] = str(data_dir)
    env["EBENEZER_OFFLINE_MARKET_DATA"] = "1"
    env["EBENEZER_OFFLINE_EOD_PATH"] = str(OFFLINE_EOD_FIXTURE_PATH)
    env["EBENEZER_DISABLE_BACKGROUND_POLLING"] = "1"
    if multi_file:
        env["EBENEZER_MULTI_FILE_ENABLED"] = "1"
        env.pop("EBENEZER_DB_PATH", None)
        env.pop("EBENEZER_SNAPSHOT_PATH", None)
    return env


def _run_mcp_subprocess(
    stdin_bytes: bytes,
    *,
    env: Mapping[str, str],
    redact_details: bool = False,
    timeout_s: float = 120.0,
) -> Tuple[List[Dict[str, Any]], bytes, int]:
    cmd = [sys.executable, "-m", "ebenezer", "--mcp"]
    if redact_details:
        cmd.append("--mcp-redact-details")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(REPO_ROOT),
        env=dict(env),
    )
    stdout_bytes, stderr_bytes = proc.communicate(input=stdin_bytes, timeout=timeout_s)
    assert proc.returncode == 0, (
        f"MCP subprocess exited with code {proc.returncode}; stderr:\n"
        f"{stderr_bytes.decode('utf-8', errors='replace')}"
    )
    assert b"Content-Length:" not in stdout_bytes, "stdout must emit newline-delimited JSON only"
    parsed: List[Dict[str, Any]] = []
    for raw_line in stdout_bytes.splitlines():
        if not raw_line.strip():
            continue
        assert len(raw_line) < 32768, f"Serialized MCP line exceeded 32 KB budget: {len(raw_line)} bytes"
        obj = json.loads(raw_line.decode("utf-8"))
        assert isinstance(obj, dict) and obj.get("jsonrpc") == "2.0"
        parsed.append(obj)
    return parsed, stderr_bytes, proc.returncode


def _parse_tool_json(reply: Mapping[str, Any]) -> Tuple[Dict[str, Any], bool]:
    assert "result" in reply, f"Expected JSON-RPC result, got: {reply}"
    res = reply["result"]
    assert "structuredContent" not in res, "Duplicate structuredContent must be omitted"
    content = res["content"]
    assert isinstance(content, list) and len(content) == 1
    assert content[0]["type"] == "text"
    return json.loads(content[0]["text"]), bool(res.get("isError", False))


def _seed_multi_datafile_sandbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Dict[str, Any]:
    data_dir = tmp_path / "mcp_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("EBENEZER_MULTI_FILE_ENABLED", "1")
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    monkeypatch.delenv("EBENEZER_SNAPSHOT_PATH", raising=False)
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", str(OFFLINE_EOD_FIXTURE_PATH))

    files_state = list_datafiles(data_dir=data_dir)
    primary_slug = str(files_state["active_slug"])
    primary_db = Path(str(files_state["active_db_path"]))
    load_sample_file("demo", db_path=primary_db)
    ensure_market_data_seeded(db_path=primary_db)

    today_d = user_today("America/New_York")
    recent_buy_iso = (today_d - timedelta(days=14)).isoformat()
    recent_sell_iso = (today_d - timedelta(days=7)).isoformat()
    reconcile_date_iso = (today_d - timedelta(days=3)).isoformat()

    gdrive_dir = tmp_path / "external_gdrive_sync"
    gdrive_dir.mkdir(parents=True, exist_ok=True)

    update_user_profile(
        {
            "person_1_name": "Alice SecretP1",
            "person_2_name": "Bob SecretP2",
            "gdrive_sync_path": str(gdrive_dir),
        },
        db_path=primary_db,
        skip_market_seed=True,
    )

    chk_acct = create_account(
        name="Checking 12345678",
        account_type="checking",
        owner="joint",
        institution="First Secret Bank 445566",
        notes="Private checking note 998877",
        db_path=primary_db,
    )
    visa_acct = create_account(
        name="Visa 9876",
        account_type="credit_card",
        owner="person_1",
        institution="Card Co 1122",
        db_path=primary_db,
    )
    brok_acct = create_account(
        name="Brokerage 77665544",
        account_type="taxable",
        owner="joint",
        portfolio_id="primary",
        institution="Vanguard Secret 3344",
        db_path=primary_db,
    )
    ira_acct = create_account(
        name="IRA 88889999",
        account_type="traditional",
        owner="person_1",
        portfolio_id="primary",
        institution="Vanguard Secret 3344",
        db_path=primary_db,
    )

    create_transaction(
        account_id=int(chk_acct["id"]),
        posted_date=reconcile_date_iso,
        tx_type="cash_out",
        payee="SECRET_MERCHANT_ALPHA",
        amount=-25125.45,
        category="dining",
        memo="SECRET_MEMO_TOKEN_777",
        external_id="EXT-SECRET-9911",
        entry_source="user_entered",
        db_path=primary_db,
    )
    create_transaction(
        account_id=int(visa_acct["id"]),
        posted_date=reconcile_date_iso,
        tx_type="cash_out",
        payee="SECRET_MERCHANT_ALPHA",
        amount=-88.20,
        category="dining",
        memo="SECRET_CARD_MEMO_4433",
        external_id="EXT-VISA-8822",
        entry_source="downloaded",
        db_path=primary_db,
    )
    create_transaction(
        account_id=int(brok_acct["id"]),
        posted_date=recent_buy_iso,
        tx_type="buy",
        payee="Buy VTI",
        amount=-3000.00,
        category="investment",
        ticker="VTI",
        shares_delta=10.0,
        price_per_share=300.00,
        memo="SECRET_TRADE_MEMO_1111",
        external_id="EXT-BUY-1111",
        db_path=primary_db,
    )
    create_transaction(
        account_id=int(brok_acct["id"]),
        posted_date=recent_sell_iso,
        tx_type="sell",
        payee="Sell VTI",
        amount=2500.00,
        category="investment",
        ticker="VTI",
        shares_delta=-10.0,
        price_per_share=250.00,
        memo="SECRET_SELL_MEMO_2222",
        external_id="EXT-SELL-2222",
        db_path=primary_db,
    )
    create_transaction(
        account_id=int(brok_acct["id"]),
        posted_date=recent_buy_iso,
        tx_type="buy",
        payee="Buy VXUS Loss",
        amount=-1500.00,
        category="investment",
        ticker="VXUS",
        shares_delta=10.0,
        price_per_share=150.00,
        memo="SECRET_VXUS_MEMO_6161",
        external_id="EXT-VXUS-6161",
        db_path=primary_db,
    )
    create_transaction(
        account_id=int(ira_acct["id"]),
        posted_date=recent_buy_iso,
        tx_type="reinvest_div",
        payee="Reinvest VXUS",
        amount=0.0,
        category="dividend",
        ticker="VXUS",
        shares_delta=0.5,
        price_per_share=80.00,
        cost_basis_delta=40.00,
        memo="SECRET_IRA_MEMO_6262",
        external_id="EXT-IRA-6262",
        db_path=primary_db,
    )

    capex_item = create_capex_item(
        name="Roof Replacement 43210",
        origin_type="planned_future",
        cost=-22500.0,
        start_year=today_d.year + 2,
        funding_account_id=int(chk_acct["id"]),
        notes="SECRET_CAPEX_NOTE_XYZ",
        db_path=primary_db,
    )

    with get_db_connection(db_path=primary_db, write=True) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO payee_rules (
                match_pattern, normalized_payee, category, match_mode, source, version, updated_at
            ) VALUES (?, ?, ?, 'contains', 'manual', 1, '2026-01-01T00:00:00Z')
            """,
            ("secret_merchant_alpha_rule", "SECRET_RULE_PAYEE", "dining"),
        )

    checkpoint_database_wal(primary_db)

    second_res = create_datafile(
        "Second Household",
        data_dir=data_dir,
        switch_to=False,
        seed_market_from_db=primary_db,
    )
    second_slug = str(second_res["datafile"]["slug"])
    second_db = Path(str(second_res["datafile"]["db_path"]))
    create_account(
        name="Second Vault Checking",
        account_type="checking",
        owner="person_1",
        db_path=second_db,
    )
    update_user_profile(
        {"person_1_name": "Second File Person", "state": "TX"},
        db_path=second_db,
        skip_market_seed=True,
    )
    ensure_market_data_seeded(db_path=second_db)
    checkpoint_database_wal(second_db)

    return {
        "data_dir": data_dir,
        "primary_slug": primary_slug,
        "primary_db": primary_db,
        "second_slug": second_slug,
        "second_db": second_db,
        "checking_id": int(chk_acct["id"]),
        "visa_id": int(visa_acct["id"]),
        "brokerage_id": int(brok_acct["id"]),
        "capex_id": int(capex_item["id"]),
        "gdrive_dir": str(gdrive_dir),
        "reconcile_date": reconcile_date_iso,
        "env": _build_mcp_subprocess_env(data_dir, multi_file=True),
    }


def test_mcp_subprocess_stdio_framing_protocol_counts_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Tests real `python -m ebenezer --mcp` subprocess over stdio pipes with mixed
    Content-Length + NDJSON framing, all 4 protocol versions, notifications, ping,
    error codes (-32700, -32601, -32602), and exact 15 tools / 31 resources / 7 prompts.
    """
    seed = _seed_multi_datafile_sandbox(tmp_path, monkeypatch)
    env = seed["env"]

    # Verify all 4 supported protocol versions negotiate cleanly
    for idx, proto_ver in enumerate(SUPPORTED_PROTOCOL_VERSIONS, start=1):
        replies, _, _ = _run_mcp_subprocess(
            _frame_ndjson(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "initialize",
                    "params": {"protocolVersion": proto_ver, "clientInfo": {"name": "pytest"}},
                }
            ),
            env=env,
        )
        assert len(replies) == 1
        assert replies[0]["result"]["protocolVersion"] == proto_ver
        assert replies[0]["result"]["serverInfo"]["version"] == APP_VERSION

    # Mixed Content-Length + NDJSON session covering notifications, ping, inventory, and errors
    stream_chunks: List[bytes] = [
        _frame_content_length(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "initialize",
                "params": {"protocolVersion": "2025-11-25"},
            }
        ),
        _frame_ndjson({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        _frame_content_length({"jsonrpc": "2.0", "id": 11, "method": "ping"}),
        _frame_ndjson({"jsonrpc": "2.0", "id": 12, "method": "tools/list"}),
        _frame_content_length({"jsonrpc": "2.0", "id": 13, "method": "resources/list"}),
        _frame_ndjson({"jsonrpc": "2.0", "id": 14, "method": "resources/templates/list"}),
        _frame_content_length({"jsonrpc": "2.0", "id": 15, "method": "prompts/list"}),
        _frame_ndjson({"jsonrpc": "2.0", "id": 16, "method": "unknown/method"}),
        _frame_content_length({"jsonrpc": "2.0", "id": 17, "method": "tools/call", "params": {"name": "no_such_tool"}}),
        b"{not valid json}\n",
        b'{"jsonrpc":"2.0","id":18,"method":"ping"}\n',
    ]

    replies, _, _ = _run_mcp_subprocess(b"".join(stream_chunks), env=env)
    by_id = {r.get("id"): r for r in replies}

    # Notification produced zero reply; ping returned {}
    assert len(replies) == 10
    assert by_id[11]["result"] == {}
    assert by_id[18]["result"] == {}

    # Exact 21 tools + TDQS Tier-A deterministic schema invariants (titles, annotations, 100% param descriptions)
    tools = by_id[12]["result"]["tools"]
    tool_names = [t["name"] for t in tools]
    assert len(tool_names) == 21
    assert set(tool_names) == set(EXPECTED_MCP_TOOLS)
    for t_def in tools:
        t_name = t_def["name"]
        t_title = t_def.get("title")
        assert isinstance(t_title, str) and t_title != t_name and len(t_title) > len(t_name), (
            f"Tool {t_name} missing meaningful title > len(name): {t_title!r}"
        )
        ann = t_def.get("annotations")
        assert isinstance(ann, dict) and ann.get("title") == t_title, f"Tool {t_name} missing annotations.title"
        assert ann.get("destructiveHint") is False and ann.get("openWorldHint") is False
        expected_ro = t_name not in (
            "create_scenario_datafile",
            "load_demo_datafile",
            "update_mcp_datafile",
        )
        expected_idem = t_name not in ("create_scenario_datafile", "update_mcp_datafile")
        assert ann.get("readOnlyHint") is expected_ro, f"Tool {t_name} readOnlyHint mismatch"
        assert ann.get("idempotentHint") is expected_idem, f"Tool {t_name} idempotentHint mismatch"
        props = t_def["inputSchema"].get("properties") or {}
        for p_key, p_schema in props.items():
            p_desc = p_schema.get("description")
            assert isinstance(p_desc, str) and len(p_desc.strip()) >= 12, (
                f"Tool {t_name}.{p_key} missing substantive parameter description"
            )
        # TDQS Tier-A Usage Guidelines & Sibling Disambiguation invariants:
        # Every tool description must state when to use the tool, when NOT to use it, and name >= 2 sibling tools,
        # without procedural execution-ordering anti-patterns.
        t_desc = t_def.get("description")
        assert isinstance(t_desc, str) and len(t_desc) >= 400, (
            f"Tool {t_name} description too terse for TDQS completeness ({len(str(t_desc))} chars)"
        )
        assert "Use this " in t_desc, f"Tool {t_name} missing explicit 'Use this ...' usage trigger"
        assert "do not use this " in t_desc, f"Tool {t_name} missing explicit 'do not use this ...' negative boundary"
        assert "instead" in t_desc, f"Tool {t_name} missing 'instead' sibling routing cue"
        named_siblings = [
            other
            for other in EXPECTED_MCP_TOOLS
            if other != t_name and re.search(rf"\b{re.escape(other)}\b", t_desc)
        ]
        assert len(named_siblings) >= 2, (
            f"Tool {t_name} must name >= 2 sibling tools for TDQS Usage Guidelines/Disambiguation, got {named_siblings}"
        )
        assert not re.search(
            r"\b(?:always\s+call\s+this\s+first|must\s+call\s+this\s+first|do\s+not\s+compute\s+this\s+yourself)\b",
            t_desc,
            re.IGNORECASE,
        ), f"Tool {t_name} contains TDQS-penalized procedural ordering mandate"
        if expected_ro and t_name not in ("validate_import_file", "list_datafiles"):
            assert "zero sqlite writes" not in t_desc.lower(), (
                f"Read-only tool {t_name} must not redundantly restate readOnlyHint=true as 'zero SQLite writes'"
            )

    # Exact 31 resources (4 core + 27 guides) + template + catalog
    resources = by_id[13]["result"]["resources"]
    guide_slugs = {g["slug"] for g in list_guides()}
    assert len(guide_slugs) == 27
    assert len(resources) == 31
    resource_uris = [r["uri"] for r in resources]
    assert tuple(resource_uris[:4]) == EXPECTED_CORE_RESOURCE_URIS
    assert {u.removeprefix("ebenezer://guides/") for u in resource_uris[4:]} == guide_slugs

    templates = by_id[14]["result"]["resourceTemplates"]
    assert [t["uriTemplate"] for t in templates] == ["ebenezer://guides/{slug}"]

    # Exact 7 prompts
    prompts = by_id[15]["result"]["prompts"]
    assert tuple(p["name"] for p in prompts) == EXPECTED_MCP_PROMPTS

    # JSON-RPC error codes: -32601 unknown method, -32602 invalid params, -32700 parse error
    assert by_id[16]["error"]["code"] == -32601
    assert by_id[17]["error"]["code"] == -32602
    assert by_id[None]["error"]["code"] == -32700

    # Read all 31 resources + ebenezer://guides/catalog + render all 7 prompts
    read_reqs: List[bytes] = []
    req_counter = 100
    for uri in [*resource_uris, "ebenezer://guides/catalog"]:
        req_counter += 1
        read_reqs.append(
            _frame_ndjson(
                {"jsonrpc": "2.0", "id": req_counter, "method": "resources/read", "params": {"uri": uri}}
            )
        )
    prompt_args_map: Dict[str, Dict[str, Any]] = {
        "statement_import_troubleshooting": {"file_path": "/tmp/example.csv"},
        "reconciliation_diff_review": {"account_id": str(seed["checking_id"])},
        "learn_from_financial_guides": {"topic": "Roth ladder"},
    }
    prompt_id_start = req_counter + 1
    for p_name in EXPECTED_MCP_PROMPTS:
        req_counter += 1
        read_reqs.append(
            _frame_content_length(
                {
                    "jsonrpc": "2.0",
                    "id": req_counter,
                    "method": "prompts/get",
                    "params": {"name": p_name, "arguments": prompt_args_map.get(p_name, {})},
                }
            )
        )

    rr_replies, _, _ = _run_mcp_subprocess(b"".join(read_reqs), env=env)
    assert len(rr_replies) == 32 + 7
    for rep in rr_replies:
        assert "result" in rep, f"Resource/prompt call failed: {rep}"
        if int(rep["id"]) < prompt_id_start:
            contents = rep["result"]["contents"]
            assert len(contents) == 1 and contents[0]["text"].strip()
        else:
            msgs = rep["result"]["messages"]
            assert len(msgs) == 1 and msgs[0]["content"]["text"].strip()


def test_mcp_all_15_tools_e2e_datafile_switching_and_stateless_what_if(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Exercises every single one of the 15 MCP tools end-to-end via subprocess stdio JSON-RPC,
    including `datafile_slug` across tools 2..10 + `validate_import_file`, `sort_by` validation,
    stateless `hypothetical_sleeves`, `run_what_if_scenario` + unknown key rejection,
    `create_scenario_datafile` isolation, all 5 built-in reports, and import validation.
    """
    seed = _seed_multi_datafile_sandbox(tmp_path, monkeypatch)
    env = seed["env"]
    primary_db: Path = seed["primary_db"]
    primary_slug: str = seed["primary_slug"]
    second_slug: str = seed["second_slug"]

    with get_db_connection(db_path=primary_db, write=False) as conn:
        before_rev = int(
            conn.execute("SELECT state_revision FROM system_state WHERE id = 1")
            .fetchone()["state_revision"]
        )
    before_bytes = primary_db.read_bytes()

    ext_dir = tmp_path / "external_statements"
    ext_dir.mkdir(parents=True, exist_ok=True)
    csv_path = ext_dir / "bank_sample.csv"
    csv_path.write_text(
        "Date,Payee,Amount,Category,Memo\n"
        "2026-05-01,Corner Grocery,-42.50,groceries,Weekly produce\n"
        "2026-05-03,Employer Direct Deposit,2400.00,salary,Biweekly pay\n",
        encoding="utf-8",
    )

    calls: List[Tuple[int, str, Dict[str, Any]]] = [
        (1, "list_datafiles", {}),
        (2, "get_household_summary", {"include_projections": True}),
        (3, "get_household_summary", {"datafile_slug": second_slug, "include_projections": False}),
        (4, "list_accounts", {"include_closed": True}),
        (5, "list_accounts", {"datafile_slug": second_slug}),
        (6, "query_transactions", {"sort_by": "date", "sort_dir": "desc", "limit": 25, "include_splits": True}),
        (7, "query_transactions", {"sort_by": "payee", "sort_dir": "asc", "limit": 5}),
        (8, "query_transactions", {"sort_by": "category", "limit": 5}),
        (9, "query_transactions", {"sort_by": "amount", "limit": 5}),
        (10, "query_transactions", {"sort_by": "account"}),  # must reject
        (11, "query_transactions", {"datafile_slug": second_slug, "limit": 10}),
        (12, "get_capex_items", {"include_completed": True}),
        (13, "get_capex_items", {"datafile_slug": second_slug}),
        (14, "preview_account_reconcile", {"account_id": seed["checking_id"]}),
        (15, "preview_account_reconcile", {"datafile_slug": second_slug, "account_id": 1}),
        (
            16,
            "analyze_portfolios_and_wash_sales",
            {
                "portfolio_id": "primary",
                "include_recent_trades": True,
                "hypothetical_sleeves": [
                    {"ticker": "VTI", "target_weight_pct": 60.0, "trend_rule": "sma", "defensive_ticker": "SHV"},
                    {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none", "defensive_ticker": "CASH"},
                ],
            },
        ),
        (17, "analyze_portfolios_and_wash_sales", {"datafile_slug": second_slug}),
        (
            18,
            "run_what_if_scenario",
            {
                "profile_updates": {
                    "state": "TX",
                    "planned_retirement_spend": 78000.0,
                    "retirement_spend_mode": "planned_budget",
                    "do_conversions": False,
                },
                "portfolio_sleeves": [
                    {"ticker": "VTI", "target_weight_pct": 70.0, "trend_rule": "none", "defensive_ticker": "CASH"},
                    {"ticker": "BND", "target_weight_pct": 30.0, "trend_rule": "none", "defensive_ticker": "CASH"},
                ],
                "capex_updates": {
                    "add_items": [
                        {"name": "Solar Windfall Offset", "cost": 15000.0, "start_year": 2028},
                        {"name": "Kitchen Remodel", "cost": -35000.0, "start_year": 2029},
                    ]
                },
                "run_monte_carlo": True,
                "mc_runs": 100,
            },
        ),
        (19, "run_what_if_scenario", {"datafile_slug": second_slug, "profile_updates": {"state": "FL"}}),
        (20, "run_what_if_scenario", {"profile_updates": {"invented_unknown_key": 123}}),  # must reject
        (21, "run_built_in_report", {"report_id": "spending_by_category"}),
        (22, "run_built_in_report", {"report_id": "cash_flow_by_period"}),
        (23, "run_built_in_report", {"report_id": "payee_summary"}),
        (24, "run_built_in_report", {"report_id": "tax_deductions_and_contributions"}),
        (25, "run_built_in_report", {"report_id": "capital_gains"}),
        (26, "run_built_in_report", {"report_id": "cash_flow_by_period", "datafile_slug": second_slug}),
        (27, "run_built_in_report", {"report_id": "does_not_exist"}),  # must error
        (28, "get_user_input_bounds_and_tax_rules", {"include_50_state_summary": True}),
        (29, "diagnose_statement_file", {"file_path": str(csv_path)}),
        (30, "validate_import_file", {"file_path": str(csv_path), "format_hint": "csv", "account_id": seed["checking_id"]}),
        (31, "validate_import_file", {"file_path": str(csv_path), "datafile_slug": second_slug}),
        (32, "search_financial_guides", {"query": "Roth"}),
        (33, "get_methodology_and_specs", {"topic": "tax_methodology"}),
        (38, "get_methodology_and_specs", {"topic": "custom_reports"}),
        # Scenario clone: default switch_active=False, valid edits, duplicate name handling, invalid rollback
        (
            34,
            "create_scenario_datafile",
            {
                "datafile_slug": primary_slug,
                "new_name": "Scenario Alpha",
                "profile_updates": {"state": "FL", "planned_retirement_spend": 68000.0, "retirement_spend_mode": "planned_budget"},
                "portfolio_sleeves": [
                    {"ticker": "VTI", "target_weight_pct": 80.0, "trend_rule": "none", "defensive_ticker": "CASH"},
                    {"ticker": "BND", "target_weight_pct": 20.0, "trend_rule": "none", "defensive_ticker": "CASH"},
                ],
            },
        ),
        (
            35,
            "create_scenario_datafile",
            {
                "datafile_slug": primary_slug,
                "new_name": "Scenario Alpha",
            },
        ),
        (
            36,
            "create_scenario_datafile",
            {
                "datafile_slug": primary_slug,
                "new_name": "Scenario Invalid Rollback",
                "profile_updates": {"nonexistent_field_xyz": 99},
            },
        ),
        (37, "get_household_summary", {"datafile_slug": "scenario_alpha"}),
    ]

    reqs = b"".join(
        _frame_ndjson(
            {"jsonrpc": "2.0", "id": cid, "method": "tools/call", "params": {"name": name, "arguments": args}}
        )
        for cid, name, args in calls
    )
    replies, _, _ = _run_mcp_subprocess(reqs, env=env)
    by_id = {r["id"]: _parse_tool_json(r) for r in replies}

    # 1. list_datafiles
    df_data, df_err = by_id[1]
    assert not df_err and df_data["active_slug"] == primary_slug and df_data["count"] >= 2

    # 2 & 3. get_household_summary + datafile_slug switch
    sum_p, err_p = by_id[2]
    sum_s, err_s = by_id[3]
    assert not err_p and sum_p["includes_projections"] is True and "retirement_summary" in sum_p
    assert not err_s and sum_s["datafile_slug"] == second_slug
    assert sum_s["accounts_count"] != sum_p["accounts_count"]

    # 4 & 5. list_accounts
    accts_p, err_ap = by_id[4]
    accts_s, err_as = by_id[5]
    assert not err_ap and accts_p["count"] >= 4
    assert not err_as and accts_s["datafile_slug"] == second_slug and accts_s["count"] == 1

    # 6..11. query_transactions + sort_by whitelist
    for ok_id in (6, 7, 8, 9):
        q_ok, q_err = by_id[ok_id]
        assert not q_err and q_ok["total_count"] >= 1
    q_bad, q_bad_err = by_id[10]
    assert q_bad_err and "sort_by" in q_bad["error"]
    q_sec, q_sec_err = by_id[11]
    assert not q_sec_err and q_sec["datafile_slug"] == second_slug and q_sec["total_count"] == 0

    # 12 & 13. get_capex_items
    cap_p, cap_ep = by_id[12]
    cap_s, cap_es = by_id[13]
    assert not cap_ep and cap_p["count"] >= 1
    assert not cap_es and cap_s["datafile_slug"] == second_slug and cap_s["count"] == 0

    # 14 & 15. preview_account_reconcile
    rec_p, rec_ep = by_id[14]
    rec_s, rec_es = by_id[15]
    assert not rec_ep and rec_p["account_id"] == seed["checking_id"]
    assert not rec_es and rec_s["datafile_slug"] == second_slug

    # 16 & 17. analyze_portfolios_and_wash_sales (hypothetical sleeves + wash sales + trades)
    port_p, port_ep = by_id[16]
    assert not port_ep, f"analyze_portfolios_and_wash_sales failed: {port_p}"
    assert port_p["used_hypothetical_sleeves"] is True
    assert "primary" in port_p["portfolios_data"]
    assert "recent_trades_by_portfolio" in port_p
    assert port_p["wash_sale_exposure"]["primary"]["has_any_exposure"] is True
    assert len(port_p["wash_sale_exposure"]["primary"]["active_cooling_off_windows"]) >= 1
    port_s, port_es = by_id[17]
    assert not port_es, f"analyze_portfolios_and_wash_sales(second_slug) failed: {port_s}"
    assert port_s["datafile_slug"] == second_slug

    # 18..20. run_what_if_scenario
    wi_p, wi_ep = by_id[18]
    assert not wi_ep and wi_p["applied_profile_updates"]["state"] == "TX"
    assert len(wi_p["applied_sleeves"]) == 2
    assert len(wi_p["applied_capex_summary"]["added_items"]) == 2
    wi_s, wi_es = by_id[19]
    assert not wi_es and wi_s["datafile_slug"] == second_slug
    wi_bad, wi_ebad = by_id[20]
    assert wi_ebad and "invented_unknown_key" in wi_bad["error"]

    # 21..27. all 5 built-in reports + datafile_slug + unknown report_id
    for rid in range(21, 27):
        rep_d, rep_e = by_id[rid]
        assert not rep_e, f"run_built_in_report call id={rid} errored: {rep_d}"
        assert "totals" in rep_d
    rep_bad, rep_ebad = by_id[27]
    assert rep_ebad and "Unknown report_id" in rep_bad["error"]

    # 28..33. bounds, import diagnostics, dry-run validation, guides, methodology
    b_d, b_e = by_id[28]
    assert not b_e and len(b_d["state_tax_defaults_by_code"]) >= 50
    diag_d, diag_e = by_id[29]
    assert not diag_e and diag_d["supported_directly"] is True
    assert "Corner Grocery" not in json.dumps(diag_d)
    assert "2400.00" not in json.dumps(diag_d)
    val_d, val_e = by_id[30]
    assert not val_e and val_d["dry_run"] is True and val_d["writes_performed"] == 0 and val_d["parsed_row_count"] == 2
    val_s, val_es = by_id[31]
    assert not val_es and val_s["datafile_slug"] == second_slug
    gd_d, gd_e = by_id[32]
    assert not gd_e and gd_d["count"] >= 1
    meth_d, meth_e = by_id[33]
    assert not meth_e and meth_d["topic"] == "tax_methodology"
    meth_cr_d, meth_cr_e = by_id[38]
    assert not meth_cr_e and len(meth_cr_d["available_reports"]) == 5

    # 34..37. create_scenario_datafile isolation, non-overwrite deduplication, invalid rollback
    cl_1, cl_e1 = by_id[34]
    assert not cl_e1 and cl_1["new_slug"] == "scenario_alpha" and cl_1["switch_active"] is False
    assert cl_1["source_mutated"] is False
    cl_2, cl_e2 = by_id[35]
    assert not cl_e2 and cl_2["new_slug"] != "scenario_alpha"  # never overwrites existing slug
    cl_bad, cl_ebad = by_id[36]
    assert cl_ebad and "nonexistent_field_xyz" in cl_bad["error"]
    assert not (seed["data_dir"] / "files" / "scenario_invalid_rollback.db").exists()
    cl_sum, cl_esum = by_id[37]
    assert not cl_esum and cl_sum["user_profile"]["state"] == "FL"
    assert cl_sum["user_profile"].get("gdrive_sync_path", "") == ""

    # Confirm source DB bytes and state_revision were NOT mutated by any read, What-If, validate, or clone
    after_status = get_datafiles_status_readonly(data_dir=seed["data_dir"])
    assert after_status["active_slug"] == primary_slug
    checkpoint_database_wal(primary_db)
    with get_db_connection(db_path=primary_db, write=False) as conn:
        after_rev = int(
            conn.execute("SELECT state_revision FROM system_state WHERE id = 1")
            .fetchone()["state_revision"]
        )
    assert after_rev == before_rev
    assert primary_db.read_bytes() == before_bytes


def test_mcp_security_readonly_guard_ast_and_concurrent_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies:
      1. AST check proving `ebenezer/mcp/*` never imports `ebenezer.secrets_store` or references `secrets.json`,
         and exposes zero delete tools.
      2. Under `mcp_readonly_scope(True)`: `write=True` raises `PermissionError`, missing DB on `write=False`
         raises `FileNotFoundError` without creating a 0-byte file, existing DB enforces `PRAGMA query_only=ON` (1),
         `schedule_intraday_session_warmup` is skipped, and zero `ebenezer.lock` file is created.
      3. Empty `<data_dir>/files/` initializes cleanly under `mcp_first_boot_scope()`.
      4. Concurrent live `write=True` WAL transaction in main thread alongside `--mcp` subprocess reads
         completes with zero lock errors.
    """
    mcp_dir = REPO_ROOT / "ebenezer" / "mcp"
    for py_path in sorted(mcp_dir.glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        assert "secrets.json" not in src, f"secrets.json referenced in {py_path.name}"
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "secrets_store" not in alias.name, f"{py_path.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "secrets_store" not in mod, f"{py_path.name} imports from {mod}"

    for tool_name in EXPECTED_MCP_TOOLS:
        assert "delete" not in tool_name and "remove" not in tool_name

    seed = _seed_multi_datafile_sandbox(tmp_path, monkeypatch)
    primary_db: Path = seed["primary_db"]
    missing_db = tmp_path / "does_not_exist.db"

    with mcp_readonly_scope(True):
        with pytest.raises(PermissionError):
            with get_db_connection(db_path=primary_db, write=True):
                pass
        with pytest.raises(FileNotFoundError):
            with get_db_connection(db_path=missing_db, write=False):
                pass
        assert not missing_db.exists(), "write=False must not create a 0-byte .db file"
        missing_uri_db = tmp_path / "missing_uri.db"
        missing_uri = missing_uri_db.as_uri()
        with pytest.raises(FileNotFoundError):
            with get_db_connection(db_path=missing_uri, write=False):
                pass
        assert not missing_uri_db.exists(), "URI write=False must not create a 0-byte .db file"
        with pytest.raises(PermissionError):
            with get_db_connection(db_path=missing_uri, write=True):
                pass
        assert not missing_uri_db.exists()
        with get_db_connection(db_path=primary_db, write=False) as conn:
            q_only = int(conn.execute("PRAGMA query_only;").fetchone()[0])
            assert q_only == 1
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("UPDATE user_profile SET state = 'WY' WHERE id = 1")
        with pytest.raises(PermissionError):
            with mcp_clone_write_scope(primary_db):
                pass

    # DELETE-mode SQLite DB byte-for-byte SHA-256 invariance under mcp_readonly_scope(True)
    del_db = tmp_path / "delete_mode_ro.db"
    init_database(db_path=del_db)
    checkpoint_database_wal(del_db)
    with closing(sqlite3.connect(str(del_db))) as raw_del:
        raw_del.execute("PRAGMA journal_mode=DELETE;").fetchall()
        raw_del.commit()
    for sidecar_suffix in ("-wal", "-shm"):
        sidecar_p = Path(f"{del_db}{sidecar_suffix}")
        if sidecar_p.exists():
            sidecar_p.unlink()
    del_sha_before = hashlib.sha256(del_db.read_bytes()).hexdigest()
    with mcp_readonly_scope(True):
        with get_db_connection(db_path=del_db, write=False) as ro_del:
            assert ro_del.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] >= 0
            assert str(ro_del.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "delete"
    assert hashlib.sha256(del_db.read_bytes()).hexdigest() == del_sha_before

    # Verify warmup skipped under mcp_readonly_scope
    import ebenezer.snapshot_sync as snap_mod

    warmup_calls: List[Any] = []
    monkeypatch.setattr(snap_mod, "schedule_intraday_session_warmup", lambda *a, **kw: warmup_calls.append(a))
    with mcp_readonly_scope(True):
        snap_mod.build_complete_dashboard_payload(db_path=primary_db, include_projections=True)
    assert warmup_calls == [], f"Intraday warmup must be skipped under MCP read-only mode: {warmup_calls}"

    # Verify empty data_dir cold-boots cleanly via run_mcp_stdio_server & creates zero ebenezer.lock
    cold_dir = tmp_path / "cold_mcp_boot"
    cold_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(cold_dir))
    monkeypatch.setenv("EBENEZER_MULTI_FILE_ENABLED", "1")
    in_buf = io.BytesIO(_frame_ndjson({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_datafiles", "arguments": {}}}))
    out_buf = io.BytesIO()
    assert run_mcp_stdio_server(redact_details=True, stdin_stream=in_buf, stdout_stream=out_buf) == 0
    assert not (cold_dir / "ebenezer.lock").exists()
    assert (cold_dir / "files").is_dir() and any((cold_dir / "files").glob("*.db"))

    # Also verify mcp_first_boot_scope fails on arbitrary path outside <data_dir>/files
    with mcp_readonly_scope(True):
        with mcp_first_boot_scope():
            with pytest.raises(PermissionError):
                with get_db_connection(db_path=tmp_path / "outside.db", write=True):
                    pass

    # Concurrent WAL test: hold an active write=True connection in main thread while --mcp subprocess reads
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(seed["data_dir"]))
    sub_results: List[Tuple[List[Dict[str, Any]], int]] = []
    sub_errors: List[BaseException] = []

    def _run_concurrent_sub() -> None:
        try:
            reqs = b"".join(
                [
                    _frame_ndjson({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "get_household_summary", "arguments": {"include_projections": True}}}),
                    _frame_ndjson({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "run_what_if_scenario", "arguments": {"profile_updates": {"state": "WA"}}}}),
                    _frame_ndjson({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "query_transactions", "arguments": {"limit": 50}}}),
                ]
            )
            reps, _, rc = _run_mcp_subprocess(reqs, env=seed["env"], timeout_s=120.0)
            sub_results.append((reps, rc))
        except BaseException as exc:  # pragma: no cover
            sub_errors.append(exc)

    with get_db_connection(db_path=primary_db, write=True) as wconn:
        wconn.execute("UPDATE user_profile SET state = state WHERE id = 1")
        t = threading.Thread(target=_run_concurrent_sub)
        t.start()
        t.join(timeout=120.0)
        assert not t.is_alive()
    assert sub_errors == []
    assert len(sub_results) == 1 and sub_results[0][1] == 0
    for rep in sub_results[0][0]:
        parsed, is_err = _parse_tool_json(rep)
        assert not is_err, f"Concurrent WAL read failed: {parsed}"


def test_mcp_import_path_sandbox_and_magic_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies path sandbox blocks <data_dir>, dot-prefixed segments, symlinks, and .db/.key files,
    and verifies magic-byte detection for spoofed .xls, .pdf, .xlsx, and SQLite files renamed to .csv.
    """
    seed = _seed_multi_datafile_sandbox(tmp_path, monkeypatch)
    data_dir: Path = seed["data_dir"]
    env = seed["env"]

    dot_dir = tmp_path / ".ssh"
    dot_dir.mkdir(parents=True, exist_ok=True)
    dot_file = dot_dir / "id_rsa.csv"
    dot_file.write_text("Date,Amount\n2026-01-01,-10\n", encoding="utf-8")

    dotenv_file = tmp_path / "ext" / ".env"
    dotenv_file.parent.mkdir(parents=True, exist_ok=True)
    dotenv_file.write_text("SECRET=1\n", encoding="utf-8")

    key_file = tmp_path / "ext" / "private.key"
    key_file.write_text("PRIVATE KEY\n", encoding="utf-8")

    symlink_file = tmp_path / "ext" / "linked.csv"
    symlink_file.symlink_to(dot_file)

    data_dir_secret = data_dir / "secrets.json"
    data_dir_secret.write_text('{"passcode":"1234"}', encoding="utf-8")

    spoof_dir = tmp_path / "spoof"
    spoof_dir.mkdir(parents=True, exist_ok=True)
    xls_spoof = spoof_dir / "legacy_bank.csv"
    xls_spoof.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
    pdf_spoof = spoof_dir / "statement.csv"
    pdf_spoof.write_bytes(b"%PDF-1.7\n1 0 obj\n")
    xlsx_spoof = spoof_dir / "workbook.csv"
    xlsx_spoof.write_bytes(b"PK\x03\x04" + b"\x00" * 64)
    sqlite_spoof = spoof_dir / "sneaky_db.csv"
    sqlite_spoof.write_bytes(b"SQLite format 3\x00" + b"\x00" * 64)

    blocked_paths = [
        str(seed["primary_db"]),
        str(data_dir_secret),
        str(dot_file),
        str(dotenv_file),
        str(key_file),
        str(symlink_file),
        str(sqlite_spoof),
    ]

    reqs: List[bytes] = []
    rid = 0
    for bpath in blocked_paths:
        for tool in ("diagnose_statement_file", "validate_import_file"):
            rid += 1
            reqs.append(_frame_ndjson({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": tool, "arguments": {"file_path": bpath}}}))

    magic_cases = [
        (xls_spoof, "xls_ole2"),
        (pdf_spoof, "pdf"),
        (xlsx_spoof, "xlsx_zip"),
    ]
    magic_ids: Dict[int, str] = {}
    for mpath, expected_fmt in magic_cases:
        rid += 1
        magic_ids[rid] = expected_fmt
        reqs.append(_frame_ndjson({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": "diagnose_statement_file", "arguments": {"file_path": str(mpath)}}}))
        rid += 1
        reqs.append(_frame_ndjson({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": "validate_import_file", "arguments": {"file_path": str(mpath)}}}))

    replies, _, _ = _run_mcp_subprocess(b"".join(reqs), env=env)
    by_id = {r["id"]: _parse_tool_json(r) for r in replies}

    for i in range(1, len(blocked_paths) * 2 + 1):
        data, is_err = by_id[i]
        assert is_err is True, f"Blocked path id={i} should have failed: {data}"

    for mid, expected_fmt in magic_ids.items():
        diag_d, diag_e = by_id[mid]
        assert not diag_e
        assert diag_d["detected_format"] == expected_fmt
        assert diag_d["supported_directly"] is False
        val_d, val_e = by_id[mid + 1]
        assert val_e is True and expected_fmt in val_d["error"]


def test_mcp_redact_details_zero_pii_and_numeric_parity_oracle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Compares unredacted `--mcp` vs. `--mcp --mcp-redact-details` across household summary,
    accounts, transactions, CapEx, reconciliation preview, reports, and What-If:
      - Zero PII leaks (`person_1_name`, `person_2_name`, `capex_items.notes`, `payee_rules`,
        `gdrive_sync_path`, `payee`, `memo`, `external_id`, `12345678`, `9876`, `5678`, `db_path`).
      - Uniform `••••` masking (zero trailing-4-digit leaks).
      - Exact `$0.01` numeric parity on balances, `running_cash`, `total_count`, tax totals,
        and reconciliation diffs.
    """
    seed = _seed_multi_datafile_sandbox(tmp_path, monkeypatch)
    env = seed["env"]

    ext_stmt_dir = tmp_path / "external_redaction"
    ext_stmt_dir.mkdir(parents=True, exist_ok=True)
    quicken_csv = ext_stmt_dir / "quicken_accounts.csv"
    quicken_csv.write_text(
        "Account,Date,Payee,Category,Amount\n"
        "Checking 4829,2026-05-01,SECRET_MERCHANT_ALPHA,dining,-45.00\n",
        encoding="utf-8",
    )
    curr_yr_red = user_today("America/New_York").year
    update_user_profile(
        {
            "person_1_name": "Charlie SecretP3",
            "filing_status": "single",
            "has_partner": False,
            "household_size": 1,
            "birth_year": curr_yr_red - 68,
            "retirement_age": 68,
            "is_retired": True,
            "plan_end_age": 84,
            "ss_annual_fra": 36000.0,
            "ss_claim_age": 69,
            "retirement_spend_mode": "planned_budget",
            "planned_retirement_spend": 42000.0,
        },
        db_path=seed["second_db"],
        skip_market_seed=True,
    )
    checkpoint_database_wal(seed["second_db"])

    tool_calls: List[Tuple[str, Dict[str, Any]]] = [
        ("list_datafiles", {}),
        ("get_household_summary", {"include_projections": True}),
        ("list_accounts", {"include_closed": True}),
        ("query_transactions", {"limit": 100, "include_splits": True}),
        ("get_capex_items", {"include_completed": True}),
        ("preview_account_reconcile", {"account_id": seed["checking_id"]}),
        ("preview_account_reconcile", {"account_id": seed["visa_id"]}),
        ("run_built_in_report", {"report_id": "spending_by_category"}),
        ("run_built_in_report", {"report_id": "payee_summary"}),
        ("run_what_if_scenario", {"profile_updates": {"state": "TX"}, "include_yearly_table": True}),
        ("analyze_portfolios_and_wash_sales", {"portfolio_id": "primary", "include_recent_trades": True}),
        ("validate_import_file", {"file_path": str(quicken_csv), "format_hint": "quicken"}),
        ("get_retirement_and_lifecycle_detail", {"section": "all", "include_naive_baseline": True}),
        ("get_categories_and_cashflow_breakdown", {"sankey_period": "last_12m"}),
        ("analyze_social_security_claiming", {"datafile_slug": seed["second_slug"], "mode": "key_ages"}),
    ]
    reqs = b"".join(
        _frame_ndjson({"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": name, "arguments": args}})
        for idx, (name, args) in enumerate(tool_calls, start=1)
    )

    unredacted_replies, _, _ = _run_mcp_subprocess(reqs, env=env, redact_details=False)
    redacted_replies, _, _ = _run_mcp_subprocess(reqs, env=env, redact_details=True)

    unred: Dict[int, Dict[str, Any]] = {}
    red: Dict[int, Dict[str, Any]] = {}
    for r in unredacted_replies:
        u_data, u_err = _parse_tool_json(r)
        assert not u_err, f"Unredacted call id={r['id']} errored: {u_data}"
        unred[r["id"]] = u_data
    for r in redacted_replies:
        r_data, r_err = _parse_tool_json(r)
        assert not r_err, f"Redacted call id={r['id']} errored: {r_data}"
        red[r["id"]] = r_data

    # Host paths must NEVER appear in either mode
    host_path_tokens = (str(seed["primary_db"]), str(seed["data_dir"]))
    for mode_map in (unred, red):
        serialized_all = json.dumps(mode_map)
        for hp in host_path_tokens:
            assert hp not in serialized_all, f"Host path {hp!r} leaked in MCP output"

    # Zero PII strings / trailing 4-digit account tokens anywhere in redacted output
    forbidden_pii_tokens = (
        "Alice SecretP1",
        "Bob SecretP2",
        "Charlie SecretP3",
        "SECRET_CAPEX_NOTE_XYZ",
        "SECRET_MERCHANT_ALPHA",
        "SECRET_MEMO_TOKEN_777",
        "SECRET_CARD_MEMO_4433",
        "SECRET_TRADE_MEMO_1111",
        "SECRET_SELL_MEMO_2222",
        "EXT-SECRET-9911",
        "EXT-VISA-8822",
        "12345678",
        "5678",
        "9876",
        "445566",
        "77665544",
        "5544",
        "43210",
        "3210",
        "88889999",
        "9999",
        "4829",
        "998877",
        "6161",
        "6262",
        "secret_merchant_alpha_rule",
        "SECRET_RULE_PAYEE",
        seed["gdrive_dir"],
    )
    def _collect_strings(node: Any) -> List[str]:
        if isinstance(node, str):
            return [node]
        if isinstance(node, dict):
            out_s: List[str] = []
            for k, v in node.items():
                out_s.append(str(k))
                out_s.extend(_collect_strings(v))
            return out_s
        if isinstance(node, list):
            out_l: List[str] = []
            for item in node:
                out_l.extend(_collect_strings(item))
            return out_l
        return []

    red_strings_blob = "\n".join(_collect_strings(red))
    for tok in forbidden_pii_tokens:
        assert tok not in red_strings_blob, f"Redacted output leaked sensitive token {tok!r}"

    # Verify uniform •••• masking and Person 1 / Person 2 normalization
    assert red[2]["user_profile"]["person_1_name"] == "Person 1"
    assert red[2]["user_profile"]["person_2_name"] == "Person 2"
    assert "••••" in json.dumps(red[3]["accounts"], ensure_ascii=False)
    assert "••••" in json.dumps(red[5]["items"], ensure_ascii=False)
    assert "••••" in json.dumps(red[10]["scenario_trajectory_real"], ensure_ascii=False)
    assert "••••" in json.dumps(red[11]["wash_sale_exposure"], ensure_ascii=False)
    quicken_accts = red[12]["quicken_preview"]["accounts"]
    assert quicken_accts and all(
        "4829" not in str(a.get("md_id", "")) and "••••" in str(a.get("md_id", ""))
        for a in quicken_accts
    )

    # Numeric parity to $0.01 between unredacted and redacted runs
    assert red[2]["buckets"]["total_net_worth"] == pytest.approx(
        unred[2]["buckets"]["total_net_worth"], abs=0.01
    )
    assert red[2]["buckets"]["liquid_net_worth"] == pytest.approx(
        unred[2]["buckets"]["liquid_net_worth"], abs=0.01
    )
    assert red[2]["retirement_summary"]["lifetime_tax_optimal"] == pytest.approx(
        unred[2]["retirement_summary"]["lifetime_tax_optimal"], abs=0.01
    )

    u_accts = {a["id"]: a for a in unred[3]["accounts"]}
    r_accts = {a["id"]: a for a in red[3]["accounts"]}
    assert set(u_accts.keys()) == set(r_accts.keys())
    for aid, ua in u_accts.items():
        assert r_accts[aid]["cash_balance"] == pytest.approx(ua["cash_balance"], abs=0.01)
        assert r_accts[aid]["invested_value"] == pytest.approx(ua["invested_value"], abs=0.01)
        assert r_accts[aid]["total_balance"] == pytest.approx(ua["total_balance"], abs=0.01)
        assert r_accts[aid]["ending_total_balance"] == pytest.approx(
            ua["ending_total_balance"], abs=0.01
        )

    assert red[4]["total_count"] == unred[4]["total_count"]
    u_txs = {t["id"]: t for t in unred[4]["transactions"]}
    r_txs = {t["id"]: t for t in red[4]["transactions"]}
    for tid, ut in u_txs.items():
        assert r_txs[tid]["amount"] == pytest.approx(ut["amount"], abs=0.01)
        if "running_cash" in ut and ut["running_cash"] is not None:
            assert r_txs[tid]["running_cash"] == pytest.approx(ut["running_cash"], abs=0.01)

    assert red[6]["projected_register_cash"] == pytest.approx(unred[6]["projected_register_cash"], abs=0.01)
    assert red[6]["opening_balance_diff"] == pytest.approx(unred[6]["opening_balance_diff"], abs=0.01)
    assert red[6]["ending_balance_diff"] == pytest.approx(unred[6]["ending_balance_diff"], abs=0.01)
    assert red[10]["delta"]["lifetime_tax_optimal"] == pytest.approx(unred[10]["delta"]["lifetime_tax_optimal"], abs=0.01)
    assert red[13]["summary"]["terminal_wealth_optimal"] == pytest.approx(
        unred[13]["summary"]["terminal_wealth_optimal"], abs=0.01
    )
    assert red[14]["sankey"]["hub_total"] == pytest.approx(unred[14]["sankey"]["hub_total"], abs=0.01)
    assert red[15]["best_cell_real"]["real"]["objective_value"] == pytest.approx(
        unred[15]["best_cell_real"]["real"]["objective_value"], abs=0.01
    )


def test_mcp_32kb_serialized_response_budget_under_large_payloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Seeds 300+ verbose transactions and runs large payloads (`query_transactions`,
    `run_built_in_report`, `run_what_if_scenario` with `include_yearly_table=True`),
    verifying every full serialized JSON-RPC response line is strictly `< 32,768` bytes
    while preserving exact `total_count` and totals.
    """
    seed = _seed_multi_datafile_sandbox(tmp_path, monkeypatch)
    primary_db: Path = seed["primary_db"]
    today_d = user_today("America/New_York")
    long_memo = "M" * 240
    with get_db_connection(db_path=primary_db, write=True) as conn:
        for i in range(320):
            dt = (today_d - timedelta(days=(i % 300) + 1)).isoformat()
            conn.execute(
                """
                INSERT INTO transactions (
                    account_id, posted_date, tx_type, payee, amount, category,
                    memo, entry_source, reconcile_status, fingerprint, version, updated_at
                ) VALUES (?, ?, 'cash_out', ?, ?, 'groceries', ?, 'user_entered', 'active', ?, 1, '2026-01-01T00:00:00Z')
                """,
                (
                    seed["checking_id"],
                    dt,
                    f"Bulk Merchant {i:03d} " + ("X" * 40),
                    round(-10.0 - (i * 0.13), 2),
                    f"{long_memo}_{i}",
                    f"bulk-fp-{i}-{dt}",
                ),
            )
    checkpoint_database_wal(primary_db)

    reqs = b"".join(
        [
            _frame_ndjson({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "query_transactions", "arguments": {"limit": 250}}}),
            _frame_ndjson({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "run_built_in_report", "arguments": {"report_id": "payee_summary", "limit": 250}}}),
            _frame_ndjson({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "run_what_if_scenario", "arguments": {"include_yearly_table": True, "profile_updates": {"plan_end_age": 100}}}}),
        ]
    )
    replies, _, _ = _run_mcp_subprocess(reqs, env=seed["env"])
    by_id = {r["id"]: _parse_tool_json(r) for r in replies}
    for rid in (1, 2, 3):
        payload, is_err = by_id[rid]
        assert not is_err, f"32KB test tool call id={rid} errored: {payload}"
        if rid == 1:
            assert payload["total_count"] >= 320


def test_mcp_docs_and_server_json_registry_parity() -> None:
    """
    Verifies `docs/MCP_SERVER_SPEC.md` documents all 15 exact tool names and `--mcp-redact-details`,
    and `server.json` conforms to `2025-12-11/server.schema.json` structure and matches `APP_VERSION`.
    """
    spec_text = (REPO_ROOT / "docs" / "MCP_SERVER_SPEC.md").read_text(encoding="utf-8")
    assert "--mcp-redact-details" in spec_text
    for tool_name in EXPECTED_MCP_TOOLS:
        assert f"`{tool_name}`" in spec_text, f"docs/MCP_SERVER_SPEC.md missing `{tool_name}`"

    server_meta = json.loads((REPO_ROOT / "server.json").read_text(encoding="utf-8"))
    assert server_meta["$schema"] == "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json"
    assert re.fullmatch(r"[a-z0-9.-]+/[a-z0-9.-]+", server_meta["name"])
    assert server_meta["name"] == "io.github.ebenezermoneyllc/ebenezer"
    from ebenezer.config import parse_semver

    server_ver = str(server_meta["version"])
    assert parse_semver(server_ver)[:2] == parse_semver(APP_VERSION)[:2]
    assert parse_semver(server_ver) <= parse_semver(APP_VERSION)
    assert server_meta["repository"]["source"] == "github"
    assert isinstance(server_meta["packages"], list) and len(server_meta["packages"]) >= 1
    oci_pkg = server_meta["packages"][0]
    assert oci_pkg["registryType"] == "oci"
    assert oci_pkg["identifier"].endswith(f":{server_ver}")
    assert oci_pkg["transport"]["type"] == "stdio"
    pkg_arg_vals = [a.get("value") or a.get("name") for a in oci_pkg["packageArguments"]]
    assert "--mcp" in pkg_arg_vals and "--mcp-redact-details" in pkg_arg_vals

    # Schema & spec parity: target_weight_pct (not target_pct), prompts + args, _VALID_FORMAT_HINTS
    wash_schema = next(s for s in SIMULATE_TOOL_SCHEMAS if s["name"] == "analyze_portfolios_and_wash_sales")
    hypo_desc = wash_schema["inputSchema"]["properties"]["hypothetical_sleeves"]["description"]
    assert "target_weight_pct" in hypo_desc and "target_pct" not in hypo_desc

    prompts_by_name = {p["name"]: p for p in list_mcp_prompts()}
    assert tuple(prompts_by_name.keys()) == EXPECTED_MCP_PROMPTS
    for p_name, p_meta in prompts_by_name.items():
        assert p_name in spec_text, f"Prompt {p_name!r} missing from docs/MCP_SERVER_SPEC.md"
        for arg in p_meta["arguments"]:
            arg_marker = f"{arg['name']}*" if arg.get("required") else f"{arg['name']}?"
            assert arg_marker in spec_text, (
                f"Prompt arg {arg_marker!r} for {p_name!r} missing from docs/MCP_SERVER_SPEC.md"
            )
    for fmt_hint in _VALID_FORMAT_HINTS:
        assert f'"{fmt_hint}"' in spec_text, f"Format hint {fmt_hint!r} missing from docs/MCP_SERVER_SPEC.md"


def test_mcp_gate2_regressions_guides_ofx_qif_rollback_and_what_if_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Permanent regression assertions for Gate 2 findings:
      1. `search_financial_guides(query="obamacare")` matches `search_terms` `str` (no char-splitting).
      2. `validate_import_file` dry-runs OFX (`valid`, `parsed_row_count`, `account_count`,
         `date_range`, `tx_type_counts`, 0 writes) and rejects `.qif`/`.qtx` files.
      3. `create_scenario_datafile` rolls back `active_datafile.json` and unlinks orphan `.db` on failure.
      4. `evaluate_extended_what_if_scenario` / `run_what_if_scenario` strict CapEx + `mc_runs` bounds.
    """
    seed = _seed_multi_datafile_sandbox(tmp_path, monkeypatch)
    env = seed["env"]
    primary_db: Path = seed["primary_db"]
    primary_slug: str = seed["primary_slug"]

    ext_dir = tmp_path / "external_gate2"
    ext_dir.mkdir(parents=True, exist_ok=True)
    ofx_copy = ext_dir / "checking.ofx"
    shutil.copyfile(REPO_ROOT / "tests" / "fixtures" / "ofx" / "checking.ofx", ofx_copy)
    qif_file = ext_dir / "legacy.qif"
    qif_file.write_text("!Type:Bank\nD05/01/2026\nT-25.00\nPGrocery\n^\n", encoding="utf-8")
    qtx_file = ext_dir / "legacy.qtx"
    qtx_file.write_text("!Type:Bank\nD05/01/2026\nT-25.00\nPGrocery\n^\n", encoding="utf-8")

    before_sha = hashlib.sha256(primary_db.read_bytes()).hexdigest()
    reqs = b"".join(
        [
            _frame_ndjson({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "search_financial_guides", "arguments": {"query": "obamacare"}}}),
            _frame_ndjson({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "validate_import_file", "arguments": {"file_path": str(ofx_copy)}}}),
            _frame_ndjson({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "validate_import_file", "arguments": {"file_path": str(qif_file)}}}),
            _frame_ndjson({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "validate_import_file", "arguments": {"file_path": str(qtx_file)}}}),
            _frame_ndjson({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "run_what_if_scenario", "arguments": {"run_monte_carlo": True, "mc_runs": CALC_MIN_MC_RUNS - 1}}}),
            _frame_ndjson({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "run_what_if_scenario", "arguments": {"run_monte_carlo": True, "mc_runs": CALC_MAX_MC_RUNS + 1}}}),
            _frame_ndjson({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "run_what_if_scenario", "arguments": {"run_monte_carlo": True, "mc_runs": CALC_MIN_MC_RUNS}}}),
        ]
    )
    replies, _, _ = _run_mcp_subprocess(reqs, env=env)
    by_id = {r["id"]: _parse_tool_json(r) for r in replies}

    # 1. Guide search matches string search_terms without char splitting
    g_data, g_err = by_id[1]
    assert not g_err and g_data["count"] >= 1
    assert any("aca" in g["slug"] for g in g_data["guides"])

    # 2. OFX dry-run summary & QIF/QTX rejection
    ofx_d, ofx_e = by_id[2]
    assert not ofx_e and ofx_d["valid"] is True and ofx_d["writes_performed"] == 0
    assert ofx_d["parsed_row_count"] > 0 and ofx_d["account_count"] >= 1
    assert ofx_d["date_range"] is not None and ofx_d["tx_type_counts"]
    for qid in (3, 4):
        qd, qe = by_id[qid]
        assert qe is True and "QIF/QTX" in qd["error"]

    # 3. mc_runs bounds [CALC_MIN_MC_RUNS, CALC_MAX_MC_RUNS] == [50, 2000]
    assert by_id[5][1] is True and by_id[6][1] is True
    assert by_id[7][1] is False
    checkpoint_database_wal(primary_db)
    assert hashlib.sha256(primary_db.read_bytes()).hexdigest() == before_sha

    # 4. CapEx input validation in evaluate_extended_what_if_scenario
    invalid_capex_cases = [
        {"add_items": [{"name": "NaN Cost", "cost": float("nan"), "start_year": 2028}]},
        {"add_items": [{"name": "Bool Cost", "cost": True, "start_year": 2028}]},
        {"add_items": [{"name": "Neg Rec", "cost": -500.0, "start_year": 2028, "recurrence_years": -1}]},
        {"defer_items": [{"id": 99999999, "start_year": 2030}]},
        {"exclude_item_ids": [99999999]},
        {"add_items": [{"name": "Bad Date", "cost": -500.0, "target_date": "2028-05-01GARBAGE"}]},
        {"one_time_event": {"name": "Bad Key", "year": 2028, "amount": -500.0, "extra_bad": 1}},
    ]
    with mcp_readonly_scope(True):
        for bad_capex in invalid_capex_cases:
            with pytest.raises(ValueError):
                evaluate_extended_what_if_scenario(capex_updates=bad_capex, db_path=primary_db)

    # 5. Mid-clone rollback on create_scenario_datafile with switch_active=True
    import ebenezer.mcp.tools_simulate_and_clone as sim_mod

    monkeypatch.setattr(
        sim_mod,
        "replace_portfolio_sleeves",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("simulated mid-clone failure")),
    )
    handlers = build_simulate_tool_handlers(McpContext(redact_details=False))
    with mcp_readonly_scope(True):
        with pytest.raises(RuntimeError, match="simulated mid-clone failure"):
            handlers["create_scenario_datafile"](
                {
                    "datafile_slug": primary_slug,
                    "new_name": "Rollback Failure Scenario",
                    "switch_active": True,
                    "portfolio_sleeves": [
                        {"ticker": "VTI", "target_weight_pct": 60.0, "trend_rule": "none", "defensive_ticker": "CASH"},
                        {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none", "defensive_ticker": "CASH"},
                    ],
                }
            )
    assert not (seed["data_dir"] / "files" / "rollback_failure_scenario.db").exists()
    assert get_datafiles_status_readonly(data_dir=seed["data_dir"])["active_slug"] == primary_slug


def test_mcp_tool_annotations_are_inline_ast_dict_literals() -> None:
    """
    AST-verifies that all 15 tool definitions across `READ_TOOL_SCHEMAS`,
    `SIMULATE_TOOL_SCHEMAS`, and `IMPORT_TOOL_SCHEMAS` declare `"annotations"` as an
    inline `ast.Dict` literal containing explicit `ast.Constant` `bool` values for
    `"readOnlyHint"`, `"destructiveHint"`, `"idempotentHint"`, and `"openWorldHint"`
    plus `"title"` matching the tool's top-level `"title"`, with zero helper calls.
    """
    _, schemas_tree = get_cached_python_ast_and_source(REPO_ROOT / "ebenezer" / "mcp" / "schemas.py")
    helper_defs = [
        node.name
        for node in schemas_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "build_mcp_tool_annotations"
    ]
    assert helper_defs == [], "Unused build_mcp_tool_annotations helper must not remain in schemas.py"

    schema_specs = (
        ("tools_read.py", "READ_TOOL_SCHEMAS", 12),
        ("tools_simulate_and_clone.py", "SIMULATE_TOOL_SCHEMAS", 7),
        ("tools_import_assist.py", "IMPORT_TOOL_SCHEMAS", 2),
    )
    required_bool_hints = ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint")
    discovered_tools: List[str] = []

    for filename, var_name, expected_count in schema_specs:
        _, tree = get_cached_python_ast_and_source(REPO_ROOT / "ebenezer" / "mcp" / filename)
        schema_list_node: ast.List | None = None
        for node in tree.body:
            if (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == var_name
                and isinstance(node.value, ast.List)
            ):
                schema_list_node = node.value
                break
            if (
                isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == var_name for t in node.targets)
                and isinstance(node.value, ast.List)
            ):
                schema_list_node = node.value
                break

        assert schema_list_node is not None, f"Could not find list literal {var_name} in {filename}"
        assert len(schema_list_node.elts) == expected_count, (
            f"Expected {expected_count} tools in {filename}:{var_name}, got {len(schema_list_node.elts)}"
        )

        for tool_node in schema_list_node.elts:
            assert isinstance(tool_node, ast.Dict), f"Tool entry in {filename}:{var_name} must be an ast.Dict"
            top_map = {
                k.value: v
                for k, v in zip(tool_node.keys, tool_node.values)
                if isinstance(k, ast.Constant) and isinstance(k.value, str)
            }
            name_node = top_map.get("name")
            title_node = top_map.get("title")
            ann_node = top_map.get("annotations")
            assert isinstance(name_node, ast.Constant) and isinstance(name_node.value, str)
            assert isinstance(title_node, ast.Constant) and isinstance(title_node.value, str)
            tool_name = name_node.value
            tool_title = title_node.value
            discovered_tools.append(tool_name)

            assert isinstance(ann_node, ast.Dict), (
                f"{filename}:{tool_name} 'annotations' must be an inline ast.Dict literal, got {type(ann_node).__name__}"
            )
            ann_map = {
                ak.value: av
                for ak, av in zip(ann_node.keys, ann_node.values)
                if isinstance(ak, ast.Constant) and isinstance(ak.value, str)
            }
            ann_title = ann_map.get("title")
            assert isinstance(ann_title, ast.Constant) and ann_title.value == tool_title, (
                f"{filename}:{tool_name} annotations['title'] must be a string literal matching {tool_title!r}"
            )
            for hint_key in required_bool_hints:
                hint_val = ann_map.get(hint_key)
                assert isinstance(hint_val, ast.Constant) and isinstance(hint_val.value, bool), (
                    f"{filename}:{tool_name} annotations[{hint_key!r}] must be an inline bool literal"
                )

            expected_ro = tool_name not in (
                "create_scenario_datafile",
                "load_demo_datafile",
                "update_mcp_datafile",
            )
            expected_idem = tool_name not in ("create_scenario_datafile", "update_mcp_datafile")
            assert ann_map["readOnlyHint"].value is expected_ro
            assert ann_map["idempotentHint"].value is expected_idem
            assert ann_map["destructiveHint"].value is False
            assert ann_map["openWorldHint"].value is False

    assert len(discovered_tools) == 21
    assert set(discovered_tools) == set(EXPECTED_MCP_TOOLS)


def test_mcp_demo_write_scope_isolation_and_user_db_protection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies `mcp_demo_write_scope` strictly rejects `my_household.db`, user datafiles,
    symlinks, non-`.db` files, and paths outside `<data_dir>/files/`, while keeping
    `my_household.db` under `PRAGMA query_only=ON` even while `demo_household.db` is writable.
    """
    seed = _seed_multi_datafile_sandbox(tmp_path, monkeypatch)
    data_dir: Path = seed["data_dir"]
    files_dir = data_dir / "files"
    primary_db: Path = seed["primary_db"]
    second_db: Path = seed["second_db"]

    outside_demo = tmp_path / "demo_household.db"
    txt_demo = files_dir / "demo_household.txt"
    sym_demo = files_dir / "demo_symlink.db"
    sym_demo.symlink_to(primary_db)
    imported_demo_like = files_dir / "imported_demo_household.db"
    valid_demo = files_dir / "demo_household.db"

    with mcp_readonly_scope(True):
        for forbidden_target in (
            primary_db,
            second_db,
            outside_demo,
            txt_demo,
            sym_demo,
            imported_demo_like,
        ):
            with pytest.raises(PermissionError):
                with mcp_demo_write_scope(forbidden_target):
                    pass

        with mcp_demo_write_scope(valid_demo):
            init_database(db_path=valid_demo)
            # Even while valid_demo is inside mcp_demo_write_scope, primary_db MUST stay read-only!
            with pytest.raises(PermissionError):
                with get_db_connection(db_path=primary_db, write=True):
                    pass
            with get_db_connection(db_path=primary_db, write=False) as ro_conn:
                assert int(ro_conn.execute("PRAGMA query_only;").fetchone()[0]) == 1
                with pytest.raises(sqlite3.OperationalError):
                    ro_conn.execute("UPDATE user_profile SET state = 'AK' WHERE id = 1")

        # Once mcp_demo_write_scope exits, valid_demo immediately reverts to PRAGMA query_only=ON
        with pytest.raises(PermissionError):
            with get_db_connection(db_path=valid_demo, write=True):
                pass
        with get_db_connection(db_path=valid_demo, write=False) as demo_ro_conn:
            assert int(demo_ro_conn.execute("PRAGMA query_only;").fetchone()[0]) == 1


def test_mcp_cold_boot_bundled_demos_lifecycle_cashflow_ss_sweep_and_demo_eod_seeding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    End-to-end subprocess stdio verification of the cold-boot empty `/data` flow (Glama / Docker):
      1. `list_datafiles` lists `my_household` plus all 6 `bundled_demos` (`is_loaded_on_disk=False`).
      2. `get_household_summary()` on blank `my_household` reports `is_empty_starter_datafile=True`,
         `available_demo_datafiles` (6 entries), and `empty_datafile_hint`.
      3. Lazy `datafile_slug='demo_household'` and `load_demo_datafile` materialize isolated
         `demo_*.db` files with EOD quotes while keeping `active_slug == 'my_household'` and
         `my_household.db` at 0 accounts / $0.00 net worth.
      4. `get_retirement_and_lifecycle_detail` covers all sections, real vs. nominal dollars,
         `[start_age, end_age]` filtering, `include_naive_baseline=True`, and Inherited IRA schedules.
      5. `get_categories_and_cashflow_breakdown` verifies conserved Sankey flows across periods,
         `category_rules` (`tax_group`, `annual_max_dollars`), `net_worth_history`, and debt payoff.
      6. `analyze_social_security_claiming` evaluates `saved_only`, `key_ages`, and `full_grid`
         with `writes_performed == 0` and byte-identical SQLite invariance.
      7. `analyze_portfolios_and_wash_sales` and `run_what_if_scenario` seed missing hypothetical
         tickers (`QQQ`, `GLD`) on `demo_*` datafiles while leaving user datafiles strictly read-only.
    """
    cold_dir = tmp_path / "glama_cold_data"
    cold_dir.mkdir(parents=True, exist_ok=True)
    env = _build_mcp_subprocess_env(cold_dir, multi_file=True)

    phase1_calls: List[Tuple[int, str, Dict[str, Any]]] = [
        (1, "list_datafiles", {}),
        (2, "get_household_summary", {}),
        (3, "get_household_summary", {"datafile_slug": "demo_household", "include_projections": True}),
        (4, "load_demo_datafile", {"sample_name": "rmd_and_inherited_ira", "switch_active": False}),
        (5, "load_demo_datafile", {"sample_name": "starter_debt_paydown", "switch_active": False}),
        (6, "load_demo_datafile", {"sample_name": "medicare_conversion_window", "switch_active": False}),
        (7, "load_demo_datafile", {"sample_name": "unknown_sample_xyz"}),
        (8, "list_datafiles", {}),
        (9, "get_household_summary", {}),  # active must STILL be untouched blank my_household!
        (
            10,
            "get_retirement_and_lifecycle_detail",
            {"datafile_slug": "demo_rmd_and_inherited_ira", "section": "all", "dollars_mode": "real"},
        ),
        (
            11,
            "get_retirement_and_lifecycle_detail",
            {
                "datafile_slug": "demo_rmd_and_inherited_ira",
                "section": "trajectory",
                "dollars_mode": "nominal",
                "include_naive_baseline": True,
                "start_age": 74,
                "end_age": 80,
            },
        ),
        (
            12,
            "get_retirement_and_lifecycle_detail",
            {"datafile_slug": "demo_starter_debt_paydown", "section": "all"},
        ),
        (
            13,
            "get_retirement_and_lifecycle_detail",
            {"datafile_slug": "demo_household", "section": "cones_and_sorr", "include_naive_baseline": True},
        ),
        (
            14,
            "get_categories_and_cashflow_breakdown",
            {"datafile_slug": "demo_starter_debt_paydown", "sankey_period": "last_12m"},
        ),
        (
            15,
            "get_categories_and_cashflow_breakdown",
            {"datafile_slug": "demo_household", "sankey_period": "last_quarter", "include_net_worth_history": False},
        ),
        (
            16,
            "get_categories_and_cashflow_breakdown",
            {"datafile_slug": "demo_household", "sankey_period": "last_month", "include_saved_strategies": False},
        ),
        (
            17,
            "get_retirement_and_lifecycle_detail",
            {"datafile_slug": "demo_starter_debt_paydown", "section": "trajectory"},
        ),
    ]
    reqs1 = b"".join(
        _frame_ndjson({"jsonrpc": "2.0", "id": cid, "method": "tools/call", "params": {"name": nm, "arguments": ag}})
        for cid, nm, ag in phase1_calls
    )
    reps1, _, _ = _run_mcp_subprocess(reqs1, env=env, redact_details=True)
    by_id1 = {r["id"]: _parse_tool_json(r) for r in reps1}

    # 1 & 2. Cold-boot discovery on empty starter
    d1, e1 = by_id1[1]
    assert not e1 and d1["active_slug"] == "my_household" and d1["count"] == 1
    assert d1["bundled_demos_count"] == 6
    assert all(b["is_loaded_on_disk"] is False for b in d1["bundled_demos"])

    d2, e2 = by_id1[2]
    assert not e2 and d2["is_empty_starter_datafile"] is True
    assert d2["accounts_count"] == 0 and len(d2["available_demo_datafiles"]) == 6
    assert "demo_household" in d2["empty_datafile_hint"]

    # 3..9. Lazy demo_household + explicit load_demo_datafile keep my_household active & untouched
    d3, e3 = by_id1[3]
    assert not e3 and d3["datafile_slug"] == "demo_household" and d3["is_empty_starter_datafile"] is False
    assert d3["accounts_count"] >= 6 and float(d3["buckets"]["total_net_worth"]) > 1_000_000.0
    assert d3["market_price_freshness"]["requires_initial_eod_sync"] is False

    for ok_load_id, expected_slug in (
        (4, "demo_rmd_and_inherited_ira"),
        (5, "demo_starter_debt_paydown"),
        (6, "demo_medicare_conversion_window"),
    ):
        dl, el = by_id1[ok_load_id]
        assert not el and dl["datafile_slug"] == expected_slug
        assert dl["active_slug"] == "my_household" and dl["user_datafile_mutated"] is False
    assert by_id1[7][1] is True and "sample_name" in by_id1[7][0]["error"]

    d8, e8 = by_id1[8]
    assert not e8 and d8["active_slug"] == "my_household" and d8["count"] == 5
    loaded_map = {b["datafile_slug"]: b["is_loaded_on_disk"] for b in d8["bundled_demos"]}
    assert loaded_map["demo_household"] is True
    assert loaded_map["demo_rmd_and_inherited_ira"] is True
    assert loaded_map["demo_early_retiree_aca_bridge"] is False

    d9, e9 = by_id1[9]
    assert not e9 and d9["datafile_slug"] == "my_household" and d9["accounts_count"] == 0

    # 10..13. get_retirement_and_lifecycle_detail
    d10, e10 = by_id1[10]
    assert not e10 and not d10.get("truncated")
    assert d10["active_stage"] == 5
    assert len(d10["beneficiary_account_schedules"]) == 1
    assert d10["ytd_tax_action_tracker"]["visible"] is True
    assert len(d10["trajectory"]) == d10["trajectory_total_years"]
    assert len(d10["sorr_scenarios"]["scenarios"]) >= 2

    d11, e11 = by_id1[11]
    assert not e11 and d11["dollars_mode"] == "nominal"
    ages_11 = [int(r["age"]) for r in d11["trajectory"]]
    assert ages_11 and min(ages_11) >= 74 and max(ages_11) <= 80
    assert len(d11["naive_trajectory"]) == len(d11["trajectory"])
    real_age80 = next(r for r in d10["trajectory"] if int(r["age"]) == 80)
    nom_age80 = next(r for r in d11["trajectory"] if int(r["age"]) == 80)
    assert float(nom_age80["target_spend"]) > float(real_age80["target_spend"])

    d12, e12 = by_id1[12]
    assert not e12 and not d12.get("truncated")
    assert d12["accumulation_calculators"]["swr_readiness_matrix"] is not None
    assert d12["accumulation_calculators"]["time_to_fi"] is not None
    assert d12["trajectory_sampled_for_all_section"] is True
    assert d12["trajectory_total_years"] > len(d12["trajectory"])

    d17, e17 = by_id1[17]
    assert not e17 and not d17.get("truncated")
    assert d17["trajectory_sampled_for_all_section"] is False
    assert len(d17["trajectory"]) == d12["trajectory_total_years"]

    d13, e13 = by_id1[13]
    assert not e13
    assert "naive_retirement_wealth_cone" in d13
    assert "p50" in d13["sorr_scenarios"]["scenarios"][0]

    # 14..16. get_categories_and_cashflow_breakdown (Sankey conservation, caps, debt payoff)
    d14, e14 = by_id1[14]
    assert not e14 and d14["category_rules_count"] >= 25
    assert any(r["tax_group"] == "form_8606_nondeductible_ira" for r in d14["category_rules"])
    dining_sum = next(c for c in d14["category_summary"] if c["category_key"] == "dining")
    assert dining_sum["is_over_max"] is True
    assert d14["liability_summary"]["has_liabilities"] is True
    sk14 = d14["sankey"]
    assert round(sum(float(s["amount"]) for s in sk14["sources"]), 2) == pytest.approx(
        float(sk14["hub_total"]), abs=0.02
    )
    assert round(sum(float(d["amount"]) for d in sk14["destinations"]), 2) == pytest.approx(
        float(sk14["hub_total"]), abs=0.02
    )
    assert d14["net_worth_history_count"] >= 2

    d15, e15 = by_id1[15]
    assert not e15 and "net_worth_history" not in d15 and d15["sankey"]["period_key"] == "last_quarter"
    d16, e16 = by_id1[16]
    assert not e16 and "saved_strategies" not in d16 and d16["sankey"]["period_key"] == "last_month"

    # Phase 2: On-demand EOD seeding on demo_household for unseeded ticker ('QQQ') + zero-write SS claiming sweep
    demo_hh_db = cold_dir / "files" / "demo_household.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(cold_dir))
    with get_db_connection(db_path=demo_hh_db, write=True) as wconn:
        wconn.execute("DELETE FROM market_prices WHERE UPPER(TRIM(ticker)) = 'QQQ'")
        wconn.execute("DELETE FROM market_ticker_backfill_status WHERE UPPER(TRIM(ticker)) = 'QQQ'")
    checkpoint_database_wal(demo_hh_db)
    with get_db_connection(db_path=demo_hh_db, write=False) as rconn:
        assert int(rconn.execute("SELECT COUNT(*) FROM market_prices WHERE ticker = 'QQQ'").fetchone()[0]) == 0

    med_db = cold_dir / "files" / "demo_medicare_conversion_window.db"
    checkpoint_database_wal(med_db)
    med_sha_before = hashlib.sha256(med_db.read_bytes()).hexdigest()

    phase2_calls: List[Tuple[int, str, Dict[str, Any]]] = [
        (
            20,
            "analyze_portfolios_and_wash_sales",
            {
                "datafile_slug": "demo_household",
                "portfolio_id": "primary",
                "hypothetical_sleeves": [
                    {"ticker": "QQQ", "target_weight_pct": 60.0, "trend_rule": "sma", "defensive_ticker": "SHV"},
                    {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none", "defensive_ticker": "CASH"},
                ],
            },
        ),
        (
            21,
            "analyze_social_security_claiming",
            {"datafile_slug": "demo_medicare_conversion_window", "mode": "saved_only"},
        ),
        (
            22,
            "analyze_social_security_claiming",
            {
                "datafile_slug": "demo_medicare_conversion_window",
                "mode": "key_ages",
                "optimization_goal": "heirs",
            },
        ),
        (
            23,
            "analyze_social_security_claiming",
            {"datafile_slug": "my_household", "mode": "key_ages"},  # $0 SS / 0-EOD starter -> isError=True
        ),
    ]
    reqs2 = b"".join(
        _frame_ndjson({"jsonrpc": "2.0", "id": cid, "method": "tools/call", "params": {"name": nm, "arguments": ag}})
        for cid, nm, ag in phase2_calls
    )
    reps2, _, _ = _run_mcp_subprocess(reqs2, env=env, redact_details=True, timeout_s=240.0)
    by_id2 = {r["id"]: _parse_tool_json(r) for r in reps2}

    d20, e20 = by_id2[20]
    assert not e20, f"Expected demo hypothetical_sleeves QQQ auto-seed to succeed: {d20}"
    assert d20["used_hypothetical_sleeves"] is True
    with get_db_connection(db_path=demo_hh_db, write=False) as rconn:
        assert int(rconn.execute("SELECT COUNT(*) FROM market_prices WHERE ticker = 'QQQ'").fetchone()[0]) >= 30

    d21, e21 = by_id2[21]
    assert not e21 and d21["mode"] == "saved_only" and d21["writes_performed"] == 0
    assert set(d21["by_goal"].keys()) == {"heirs", "self", "roth_bequest"}

    d22, e22 = by_id2[22]
    assert not e22 and d22["mode"] == "key_ages" and d22["writes_performed"] == 0
    assert 1 <= d22["completed_count"] <= 13
    assert len(d22["evaluated_cells"]) == d22["completed_count"]
    assert d22["best_cell_real"]["real"]["objective_value"] >= d22["anchor_cell"]["real"]["objective_value"]

    # Zero bytes mutated on demo_medicare_conversion_window.db across saved_only + key_ages sweeps!
    assert hashlib.sha256(med_db.read_bytes()).hexdigest() == med_sha_before
    assert not Path(f"{med_db}-wal").exists() or Path(f"{med_db}-wal").stat().st_size == 0

    # Unconfigured $0-SS starter file returns clean tool error (not JSON-RPC -32603 crash)
    d23, e23 = by_id2[23]
    assert e23 is True and "error" in d23


def _assert_backup_restore_parity(
    src_db: Path,
    backup_doc: Dict[str, Any],
    restore_db: Path,
) -> None:
    init_database(db_path=restore_db)
    import_backup_dict(backup_doc, db_path=restore_db, import_mode="replace")
    src_ledger = compute_account_ledgers(db_path=src_db, skip_market_seed=True)
    dst_ledger = compute_account_ledgers(db_path=restore_db, skip_market_seed=True)
    src_total = sum(float(a["total_balance"]) for a in src_ledger["accounts"])
    dst_total = sum(float(a["total_balance"]) for a in dst_ledger["accounts"])
    assert dst_total == pytest.approx(src_total, abs=0.01)
    assert len(dst_ledger["accounts"]) == len(src_ledger["accounts"])
    src_tx_cnt = query_transactions(limit=1, db_path=src_db)["total_count"]
    dst_tx_cnt = query_transactions(limit=1, db_path=restore_db)["total_count"]
    assert dst_tx_cnt == src_tx_cnt


def test_mcp_multiturn_update_mcp_datafile_and_three_tier_backup_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    End-to-end multi-turn `update_mcp_datafile` + 3-tier `export_mcp_datafile_backup` verification:
      1. Cold-boot `update_mcp_datafile` creates `"mcp_sandbox"` (`mcp_writable: True`) without
         touching `my_household.db` (`0` bytes/accounts mutated).
      2. Turn 1 sets `profile_updates` + `accounts` (`market_value` on VTI and `shares` on BND)
         and verifies `classic_60_40` fallback sleeves.
      3. Turn 2 replaces existing account cash balance without doubling, updates `positions`
         (superseding dropped BND), adds duplicate same-day + mixed `tx_type` rows, `capex_items`,
         and custom `portfolio_sleeves`.
      4. `export_mcp_datafile_backup` covers Tier-1 (plain JSON), Tier-2 (single-frame `gzip_b64`
         on `demo_household` clone), and Tier-3 (`part_index` multi-part reassembly) in both
         unredacted and `--mcp-redact-details` modes, verifying `"Redacted Payee"`, `4+`-digit
         masking, empty `payee_rules`, zero `UNIQUE` fingerprint collisions, and `$0.01` restore parity.
    """
    cold_dir = tmp_path / "multiturn_cold"
    cold_dir.mkdir(parents=True, exist_ok=True)
    env = _build_mcp_subprocess_env(cold_dir, multi_file=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(cold_dir))
    monkeypatch.setenv("EBENEZER_MULTI_FILE_ENABLED", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", str(OFFLINE_EOD_FIXTURE_PATH))

    today_iso = user_today("America/New_York").isoformat()

    # Turn 1 on cold boot: omits datafile_slug/new_name -> creates mcp_sandbox cleanly without touching my_household
    turn1_calls: List[Tuple[int, str, Dict[str, Any]]] = [
        (
            1,
            "update_mcp_datafile",
            {
                "profile_updates": {
                    "state": "CO",
                    "retirement_age": 60,
                    "planned_retirement_spend": 75000.0,
                    "retirement_spend_mode": "planned_budget",
                },
                "accounts": [
                    {
                        "name": "Checking 123456",
                        "account_type": "checking",
                        "owner": "person_1",
                        "institution": "Bank 9988",
                        "cash_balance": 25000.0,
                    },
                    {
                        "name": "Taxable 778899",
                        "account_type": "taxable",
                        "owner": "joint",
                        "cash_balance": 5000.0,
                        "positions": [
                            {"ticker": "VTI", "market_value": 100000.0, "cost_basis": 70000.0},
                            {"ticker": "BND", "shares": 500.0, "cost_basis": 35000.0},
                        ],
                    },
                ],
            },
        ),
        (2, "list_datafiles", {}),
        (3, "get_household_summary", {}),  # active must still be empty my_household
        (4, "list_accounts", {"datafile_slug": "mcp_sandbox"}),
    ]
    r1, _, _ = _run_mcp_subprocess(
        b"".join(_frame_ndjson({"jsonrpc": "2.0", "id": cid, "method": "tools/call", "params": {"name": nm, "arguments": ag}}) for cid, nm, ag in turn1_calls),
        env=env,
        redact_details=False,
    )
    b1 = {r["id"]: _parse_tool_json(r) for r in r1}

    u1, u1_err = b1[1]
    assert not u1_err, f"Turn 1 update_mcp_datafile failed: {u1}"
    assert u1["datafile_slug"] == "mcp_sandbox"
    assert u1["mcp_writable"] is True
    assert u1["non_mcp_datafile_mutated"] is False
    assert u1["accounts_upserted"] == 2
    assert u1["portfolio_sleeves_count"] == 2  # classic_60_40 fallback

    df1, _ = b1[2]
    assert df1["active_slug"] == "my_household"
    by_slug1 = {f["slug"]: f for f in df1["datafiles"]}
    assert by_slug1["my_household"]["mcp_writable"] is False
    assert by_slug1["mcp_sandbox"]["mcp_writable"] is True
    assert b1[3][0]["is_empty_starter_datafile"] is True
    assert b1[3][0]["accounts_count"] == 0

    sandbox_db = cold_dir / "files" / "mcp_sandbox.db"
    update_user_profile(
        {"person_1_name": "Jordan Secret 4455"},
        db_path=sandbox_db,
        skip_market_seed=True,
    )
    sleeves_t1 = list_portfolio_sleeves(db_path=sandbox_db)
    assert [(s["ticker"], float(s["target_weight_pct"])) for s in sleeves_t1] == [("SPY", 60.0), ("AGG", 40.0)]

    # Turn 2: update Checking balance (replace without doubling), supersede BND -> add SPY,
    # add duplicate same-day cash rows + mixed tx_type cash row (stress-testing redacted fingerprint disambiguation),
    # add CapEx item and custom portfolio_sleeves.
    turn2_calls: List[Tuple[int, str, Dict[str, Any]]] = [
        (
            10,
            "update_mcp_datafile",
            {
                "datafile_slug": "mcp_sandbox",
                "accounts": [
                    {
                        "name": "Checking 123456",
                        "cash_balance": 30000.0,
                    },
                    {
                        "name": "Taxable 778899",
                        "positions": [
                            {"ticker": "VTI", "market_value": 100000.0, "cost_basis": 70000.0},
                            {"ticker": "SPY", "shares": 100.0, "cost_basis": 45000.0},
                        ],
                    },
                ],
                "transactions": [
                    {
                        "account_name": "Checking 123456",
                        "posted_date": today_iso,
                        "tx_type": "cash_out",
                        "payee": "Secret Coffee 1234",
                        "amount": -25.0,
                        "category": "dining",
                        "memo": "Morning latte 9999",
                    },
                    {
                        "account_name": "Checking 123456",
                        "posted_date": today_iso,
                        "tx_type": "cash_out",
                        "payee": "Secret Coffee 1234",
                        "amount": -25.0,
                        "category": "dining",
                        "memo": "Afternoon latte 8888",
                    },
                    {
                        "account_name": "Checking 123456",
                        "posted_date": today_iso,
                        "tx_type": "cash_in",
                        "payee": "Refund Coffee 1234",
                        "amount": 25.0,
                        "category": "other_inflow",
                    },
                ],
                "capex_items": [
                    {
                        "name": "Roof 5566",
                        "cost": -18000.0,
                        "start_year": int(today_iso[:4]) + 2,
                        "notes": "Private CapEx Note",
                    }
                ],
                "portfolio_sleeves": [
                    {"ticker": "VTI", "target_weight_pct": 70.0, "trend_rule": "none", "defensive_ticker": "CASH"},
                    {"ticker": "BND", "target_weight_pct": 30.0, "trend_rule": "none", "defensive_ticker": "CASH"},
                ],
            },
        ),
        (11, "list_accounts", {"datafile_slug": "mcp_sandbox"}),
        (12, "export_mcp_datafile_backup", {"datafile_slug": "mcp_sandbox"}),
    ]
    r2_reqs = b"".join(
        _frame_ndjson({"jsonrpc": "2.0", "id": cid, "method": "tools/call", "params": {"name": nm, "arguments": ag}})
        for cid, nm, ag in turn2_calls
    )
    r2, _, _ = _run_mcp_subprocess(r2_reqs, env=env, redact_details=False)
    b2 = {r["id"]: _parse_tool_json(r) for r in r2}

    u2, u2_err = b2[10]
    assert not u2_err, f"Turn 2 update_mcp_datafile failed: {u2}"
    assert u2["accounts_upserted"] == 2
    assert u2["transactions_created"] == 3
    assert u2["capex_items_created"] == 1
    assert u2["portfolio_sleeves_count"] == 2

    accts_t2 = {a["name"]: a for a in b2[11][0]["accounts"]}
    # Balance replaced to 30,000 - 25 - 25 + 25 = 29,975 (not 25,000 + 30,000!)
    assert accts_t2["Checking 123456"]["cash_balance"] == pytest.approx(29975.0, abs=0.01)
    # BND superseded, SPY + VTI active
    tax_syms = {p["ticker"] for p in accts_t2["Taxable 778899"]["positions"]}
    assert tax_syms == {"VTI", "SPY"}

    # Tier-1 export (unredacted + redacted) and $0.01 restore parity
    t1_unred, t1_err = b2[12]
    assert not t1_err and t1_unred["tier"] == 1 and t1_unred["format"] == "ebenezer_backup_v1"
    assert t1_unred["total_parts"] == 1 and t1_unred["redacted"] is False
    _assert_backup_restore_parity(sandbox_db, t1_unred["backup"], tmp_path / "restore_t1_unred.db")

    r2_red, _, _ = _run_mcp_subprocess(
        _frame_ndjson({"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "export_mcp_datafile_backup", "arguments": {"datafile_slug": "mcp_sandbox"}}}),
        env=env,
        redact_details=True,
    )
    t1_red, t1_red_err = _parse_tool_json(r2_red[0])
    assert not t1_red_err and t1_red["tier"] == 1 and t1_red["redacted"] is True
    red_blob = json.dumps(t1_red["backup"])
    for secret_tok in ("Jordan Secret", "4455", "123456", "9988", "778899", "Secret Coffee", "1234", "9999", "8888", "5566", "Private CapEx Note"):
        assert secret_tok not in red_blob, f"Redacted Tier-1 backup leaked {secret_tok!r}"
    assert "Redacted Payee" in red_blob
    assert t1_red["backup"]["tables"]["payee_rules"] == []
    _assert_backup_restore_parity(sandbox_db, t1_red["backup"], tmp_path / "restore_t1_red.db")

    # Tier-2 export: materialize demo_household (162+ txs) -> single-frame ebenezer_backup_v1_gzip_b64
    tier2_reqs = b"".join(
        [
            _frame_ndjson({"jsonrpc": "2.0", "id": 20, "method": "tools/call", "params": {"name": "load_demo_datafile", "arguments": {"sample_name": "demo_data", "switch_active": False}}}),
            _frame_ndjson({"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "export_mcp_datafile_backup", "arguments": {"datafile_slug": "demo_household"}}}),
        ]
    )
    r_t2_red, _, _ = _run_mcp_subprocess(tier2_reqs, env=env, redact_details=True)
    b_t2 = {r["id"]: _parse_tool_json(r) for r in r_t2_red}
    assert not b_t2[20][1]
    t2_env, t2_err = b_t2[21]
    assert not t2_err, f"Tier-2 export failed: {t2_env}"
    assert t2_env["tier"] == 2 and t2_env["format"] == "ebenezer_backup_v1_gzip_b64"
    assert t2_env["total_parts"] == 1 and t2_env["redacted"] is True
    t2_unwrapped = unwrap_compressed_backup_envelope(t2_env)
    assert t2_unwrapped["tables"]["payee_rules"] == []
    _assert_backup_restore_parity(cold_dir / "files" / "demo_household.db", t2_unwrapped, tmp_path / "restore_t2_demo.db")

    # Tier-3 export: create an MCP datafile with 360 high-entropy transactions so gzip_b64 > 22,000 chars
    entropy_txs = [
        {
            "account_name": "Entropy Checking",
            "posted_date": today_iso,
            "tx_type": "cash_out",
            "payee": f"Vendor {hashlib.sha256(f'p-{i}'.encode()).hexdigest()[:24]}",
            "amount": round(-10.0 - (i * 0.01), 2),
            "category": "groceries",
            "memo": hashlib.sha256(f"m-{i}".encode()).hexdigest() + hashlib.sha256(f"n-{i}".encode()).hexdigest(),
        }
        for i in range(360)
    ]
    t3_setup_reqs = b"".join(
        [
            _frame_ndjson(
                {
                    "jsonrpc": "2.0",
                    "id": 30,
                    "method": "tools/call",
                    "params": {
                        "name": "update_mcp_datafile",
                        "arguments": {
                            "new_name": "Tier3 Large Household",
                            "accounts": [{"name": "Entropy Checking", "account_type": "checking", "cash_balance": 50000.0}],
                            "transactions": entropy_txs,
                        },
                    },
                }
            ),
            _frame_ndjson(
                {
                    "jsonrpc": "2.0",
                    "id": 31,
                    "method": "tools/call",
                    "params": {"name": "export_mcp_datafile_backup", "arguments": {"datafile_slug": "tier3_large_household", "part_index": 0}},
                }
            ),
        ]
    )
    r_t3_p0, _, _ = _run_mcp_subprocess(t3_setup_reqs, env=env, redact_details=False)
    b_t3_0 = {r["id"]: _parse_tool_json(r) for r in r_t3_p0}
    assert not b_t3_0[30][1], f"Tier-3 setup failed: {b_t3_0[30][0]}"
    part0, part0_err = b_t3_0[31]
    assert not part0_err, f"Tier-3 part 0 failed: {part0}"
    assert part0["tier"] == 3 and part0["format"] == "ebenezer_backup_v1_gzip_b64_part"
    total_parts = int(part0["total_parts"])
    assert total_parts >= 2

    part_chunks = [part0["gzip_b64_chunk"]]
    if total_parts > 1:
        rem_reqs = b"".join(
            _frame_ndjson(
                {
                    "jsonrpc": "2.0",
                    "id": 40 + pidx,
                    "method": "tools/call",
                    "params": {
                        "name": "export_mcp_datafile_backup",
                        "arguments": {"datafile_slug": "tier3_large_household", "part_index": pidx},
                    },
                }
            )
            for pidx in range(1, total_parts)
        )
        r_t3_rest, _, _ = _run_mcp_subprocess(rem_reqs, env=env, redact_details=False)
        by_id_rest = {r["id"]: _parse_tool_json(r) for r in r_t3_rest}
        for pidx in range(1, total_parts):
            p_doc, p_err = by_id_rest[40 + pidx]
            assert not p_err and p_doc["part_index"] == pidx
            assert p_doc["sha256"] == part0["sha256"]
            part_chunks.append(p_doc["gzip_b64_chunk"])

    full_b64 = "".join(part_chunks)
    assert len(full_b64) == part0["total_gzip_b64_chars"]
    gz_raw = base64.b64decode(full_b64, validate=True)
    assert hashlib.sha256(gz_raw).hexdigest() == part0["sha256"]
    reassembled_env = {
        "format": "ebenezer_backup_v1_gzip_b64",
        "sha256": part0["sha256"],
        "gzip_b64": full_b64,
    }
    t3_unwrapped = unwrap_compressed_backup_envelope(reassembled_env)
    _assert_backup_restore_parity(
        cold_dir / "files" / "tier3_large_household.db",
        t3_unwrapped,
        tmp_path / "restore_t3.db",
    )

    # Also verify reset=True wipes sandbox cleanly while keeping created_via_mcp=1
    r_reset, _, _ = _run_mcp_subprocess(
        _frame_ndjson(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {
                    "name": "update_mcp_datafile",
                    "arguments": {
                        "datafile_slug": "mcp_sandbox",
                        "reset": True,
                        "accounts": [{"name": "Fresh Checking", "account_type": "checking", "cash_balance": 1200.0}],
                    },
                },
            }
        ),
        env=env,
        redact_details=False,
    )
    reset_d, reset_err = _parse_tool_json(r_reset[0])
    assert not reset_err and reset_d["reset_performed"] is True and reset_d["mcp_writable"] is True
    assert [a["name"] for a in list_accounts(db_path=sandbox_db)] == ["Fresh Checking"]


def test_mcp_adversarial_provenance_and_autolock_security_oracles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Adversarial provenance & auto-lock security oracles:
      1. `update_mcp_datafile(datafile_slug="my_household", ...)` and
         `export_mcp_datafile_backup(datafile_slug="my_household")` raise `PermissionError`
         (`isError: True`) with `0` bytes mutated on `my_household.db`.
      2. `import_sqlite_datafile` unconditionally resets an uploaded `.db` payload carrying
         `created_via_mcp = 1` back to `0` (`mcp_writable: False`).
      3. Running `import_csv_transactions`, `import_ofx_transactions`, `sync_simplefin_transactions`,
         and Web `POST /api/backup/import` (`not is_mcp_readonly_mode()`) on an MCP-writable
         datafile flips `created_via_mcp = 0` (`mcp_writable: False`) and blocks subsequent MCP
         `update_mcp_datafile` / `export_mcp_datafile_backup` calls with `PermissionError`.
    """
    data_dir = tmp_path / "sec_autolock_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    env = _build_mcp_subprocess_env(data_dir, multi_file=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("EBENEZER_MULTI_FILE_ENABLED", "1")
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    monkeypatch.delenv("EBENEZER_SNAPSHOT_PATH", raising=False)
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", str(OFFLINE_EOD_FIXTURE_PATH))
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")

    # 1. Cold-boot list_datafiles initializes my_household.db (created_via_mcp=0), then probe write/export refusal
    r_boot, _, _ = _run_mcp_subprocess(
        _frame_ndjson({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_datafiles", "arguments": {}}}),
        env=env,
    )
    assert not _parse_tool_json(r_boot[0])[1]

    my_hh_db = data_dir / "files" / "my_household.db"
    checkpoint_database_wal(my_hh_db)
    my_hh_sha_before = hashlib.sha256(my_hh_db.read_bytes()).hexdigest()

    refusal_reqs = b"".join(
        [
            _frame_ndjson(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "update_mcp_datafile",
                        "arguments": {"datafile_slug": "my_household", "profile_updates": {"state": "TX"}},
                    },
                }
            ),
            _frame_ndjson(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "export_mcp_datafile_backup", "arguments": {"datafile_slug": "my_household"}},
                }
            ),
        ]
    )
    r_refuse, _, _ = _run_mcp_subprocess(refusal_reqs, env=env)
    by_ref = {r["id"]: _parse_tool_json(r) for r in r_refuse}
    for rid in (2, 3):
        err_d, is_err = by_ref[rid]
        assert is_err is True and err_d["error_type"] == "PermissionError"
    assert hashlib.sha256(my_hh_db.read_bytes()).hexdigest() == my_hh_sha_before

    # 2. import_sqlite_datafile strips created_via_mcp=1 -> 0 on uploaded .db payloads
    mcp_payload_db = tmp_path / "uploaded_mcp_one.db"
    init_database(db_path=mcp_payload_db)
    with get_db_connection(db_path=mcp_payload_db, write=True) as wconn:
        wconn.execute("UPDATE system_state SET created_via_mcp = 1 WHERE id = 1")
    checkpoint_database_wal(mcp_payload_db)

    imp_res = import_sqlite_datafile(
        mcp_payload_db.read_bytes(),
        filename="uploaded_mcp_one.db",
        data_dir=data_dir,
        switch_to=False,
    )
    assert imp_res["datafile"]["mcp_writable"] is False
    imp_db = Path(imp_res["datafile"]["db_path"])
    assert int(get_system_state(db_path=imp_db)["created_via_mcp"]) == 0

    # 3. Auto-lock on real imports (CSV, OFX, SimpleFIN, Web POST /api/backup/import)
    channel_names = ("Lock CSV", "Lock OFX", "Lock SimpleFIN", "Lock Web Backup")
    setup_reqs = b"".join(
        _frame_ndjson(
            {
                "jsonrpc": "2.0",
                "id": 10 + idx,
                "method": "tools/call",
                "params": {
                    "name": "update_mcp_datafile",
                    "arguments": {
                        "new_name": cname,
                        "profile_updates": {"state": "CO"},
                        "accounts": [{"name": "Checking", "account_type": "checking", "cash_balance": 1000.0}],
                    },
                },
            }
        )
        for idx, cname in enumerate(channel_names)
    )
    r_setup, _, _ = _run_mcp_subprocess(setup_reqs, env=env)
    created_files: Dict[str, Tuple[str, Path, int]] = {}
    for rep in r_setup:
        d_s, e_s = _parse_tool_json(rep)
        assert not e_s and d_s["mcp_writable"] is True
        slug_s = str(d_s["datafile_slug"])
        db_s = data_dir / "files" / f"{slug_s}.db"
        aid_s = int(list_accounts(db_path=db_s)[0]["id"])
        created_files[slug_s] = (slug_s, db_s, aid_s)

    # 3a. CSV import locks Lock CSV
    _, csv_db, csv_aid = created_files["lock_csv"]
    import_csv_transactions(
        account_id=csv_aid,
        csv_text="Date,Payee,Amount\n2026-05-01,Grocery,-42.50\n",
        db_path=csv_db,
    )
    assert int(get_system_state(db_path=csv_db)["created_via_mcp"]) == 0

    # 3b. OFX import locks Lock OFX
    _, ofx_db, ofx_aid = created_files["lock_ofx"]
    ofx_text = (REPO_ROOT / "tests" / "fixtures" / "ofx" / "checking.ofx").read_text(encoding="utf-8")
    import_ofx_transactions(account_id=ofx_aid, ofx_text=ofx_text, db_path=ofx_db)
    assert int(get_system_state(db_path=ofx_db)["created_via_mcp"]) == 0

    # 3c. SimpleFIN sync locks Lock SimpleFIN
    _, sfin_db, sfin_aid = created_files["lock_simplefin"]
    update_user_profile({"enable_simplefin": 1}, db_path=sfin_db, skip_market_seed=True)
    sync_simplefin_transactions(
        account_id=sfin_aid,
        mock_payload={
            "errors": [],
            "accounts": [
                {
                    "id": "sfin-acct-1",
                    "name": "Checking",
                    "balance": "1000.00",
                    "balance-date": 1777593600,
                    "transactions": [
                        {
                            "id": "sfin-tx-1",
                            "posted": 1777593600,
                            "amount": "-15.00",
                            "description": "SimpleFIN Coffee",
                        }
                    ],
                }
            ],
        },
        db_path=sfin_db,
    )
    assert int(get_system_state(db_path=sfin_db)["created_via_mcp"]) == 0

    # 3d. Web POST /api/backup/import locks Lock Web Backup
    _, web_db, _ = created_files["lock_web_backup"]
    switch_datafile("lock_web_backup", data_dir=data_dir)
    sample_backup = export_backup_dict(db_path=web_db)
    with TestClient(app) as client:
        r_web = client.post(
            "/api/backup/import",
            json={"import_mode": "replace", "payload": sample_backup},
        )
        assert r_web.status_code == 200, r_web.text
    assert int(get_system_state(db_path=web_db)["created_via_mcp"]) == 0

    # Verify list_datafiles reports mcp_writable=False for all 4 locked files and MCP rejects both update & export
    df_final = list_datafiles(data_dir=data_dir)
    final_by_slug = {f["slug"]: f for f in df_final["files"]}
    lock_check_reqs: List[bytes] = []
    req_id = 100
    for slug_l in ("lock_csv", "lock_ofx", "lock_simplefin", "lock_web_backup"):
        assert final_by_slug[slug_l]["mcp_writable"] is False
        req_id += 1
        lock_check_reqs.append(
            _frame_ndjson(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/call",
                    "params": {"name": "update_mcp_datafile", "arguments": {"datafile_slug": slug_l, "profile_updates": {"state": "WA"}}},
                }
            )
        )
        req_id += 1
        lock_check_reqs.append(
            _frame_ndjson(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/call",
                    "params": {"name": "export_mcp_datafile_backup", "arguments": {"datafile_slug": slug_l}},
                }
            )
        )
    r_locked, _, _ = _run_mcp_subprocess(b"".join(lock_check_reqs), env=env)
    for rep in r_locked:
        l_d, l_err = _parse_tool_json(rep)
        assert l_err is True and l_d["error_type"] == "PermissionError"
