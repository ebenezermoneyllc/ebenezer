"""
Python <-> JS parity and SQLite `EB_LOWER` / payee / portfolio contract tests for
`ebenezer/text_keys.py` and `ebenezer/static/js/eb_text_key.js`.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import unicodedata
from typing import Any, Dict, List

import pytest

from tests.e2e._cdp_helper import find_node_binary
from ebenezer.db import (
    accounts_and_portfolios,
    backup_io,
    categories_and_payees,
    connection,
    transactions,
)
from ebenezer.ingestion import import_csv_transactions, inspect_csv_headers_and_preview
from ebenezer.text_keys import normalize_display_text, normalize_text_key

REPO_ROOT = Path(__file__).resolve().parent.parent
JS_TEXT_KEY_PATH = REPO_ROOT / "ebenezer" / "static" / "js" / "eb_text_key.js"

EXPECTED_WHITESPACE_CODEPOINTS: List[int] = [
    0x0009,
    0x000A,
    0x000B,
    0x000C,
    0x000D,
    0x001C,
    0x001D,
    0x001E,
    0x001F,
    0x0020,
    0x0085,
    0x00A0,
    0x1680,
    0x2000,
    0x2001,
    0x2002,
    0x2003,
    0x2004,
    0x2005,
    0x2006,
    0x2007,
    0x2008,
    0x2009,
    0x200A,
    0x2028,
    0x2029,
    0x202F,
    0x205F,
    0x3000,
]


def _eval_js_text_key_batch(inputs: List[Any]) -> Dict[str, List[str]]:
    node_bin = find_node_binary()
    if not node_bin:
        raise RuntimeError("Node.js binary is required for Python <-> JS text-key parity tests.")
    node_script = (
        "const fs = require('fs');\n"
        "const vm = require('vm');\n"
        "const ctx = {};\n"
        "vm.runInNewContext(fs.readFileSync(process.argv[1], 'utf8'), ctx);\n"
        "const { key, display } = ctx.EB_TEXT_KEY;\n"
        "const inputs = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "process.stdout.write(JSON.stringify({\n"
        "  keys: inputs.map((v) => key(v)),\n"
        "  displays: inputs.map((v) => display(v)),\n"
        "}));\n"
    )
    proc = subprocess.run(
        [node_bin, "-e", node_script, str(JS_TEXT_KEY_PATH)],
        input=json.dumps(inputs),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_python_whitespace_set_matches_29_unicode_codepoints() -> None:
    actual_ws = [
        cp
        for cp in range(0x110000)
        if not (0xD800 <= cp <= 0xDFFF) and chr(cp).isspace()
    ]
    assert actual_ws == EXPECTED_WHITESPACE_CODEPOINTS
    assert 0xFEFF not in actual_ws


def test_python_and_js_text_key_parity_across_all_assigned_codepoints_and_edge_cases() -> None:
    assigned_chars = [
        chr(cp)
        for cp in range(0x110000)
        if not (0xD800 <= cp <= 0xDFFF) and unicodedata.category(chr(cp)) != "Cn"
    ]
    assert len(assigned_chars) > 140_000

    whitespace_between_words = [
        f"{chr(cp)}Alpha{chr(cp)}{chr(cp)}Beta{chr(cp)}"
        for cp in EXPECTED_WHITESPACE_CODEPOINTS
    ]
    hand_picked: List[Any] = [
        None,
        "",
        0,
        False,
        "Café Bistro",
        unicodedata.normalize("NFD", "Café Bistro"),
        "GROßMARKT STRAßE",
        "İSTANBUL MARKET",
        "ﬁdelityﬁnancial",
        "ＶＡＮＧＵＡＲＤ　ＥＴＦ",
        "Whole\u00a0Foods\u00a0Market",
        "\tTrader\t\tJoe's\nStore ",
        "  Cafe   du    Monde  ",
        "ΟΔΟΣ ΑΣ",
        "ΟΔΟΣ ΣΑ",
        "Word\ufeffWord",
        "\ufeffLeadingBomAndSpace  Trailing\ufeff",
        "A\u0308\u00a0\tB\u0327\u0301",
    ]
    all_inputs: List[Any] = hand_picked + whitespace_between_words + assigned_chars
    py_keys = [normalize_text_key(v) for v in all_inputs]
    py_displays = [normalize_display_text(v) for v in all_inputs]
    js_res = _eval_js_text_key_batch(all_inputs)

    key_diffs = [
        (idx, repr(all_inputs[idx]), py_keys[idx], js_res["keys"][idx])
        for idx in range(len(all_inputs))
        if py_keys[idx] != js_res["keys"][idx]
    ]
    display_diffs = [
        (idx, repr(all_inputs[idx]), py_displays[idx], js_res["displays"][idx])
        for idx in range(len(all_inputs))
        if py_displays[idx] != js_res["displays"][idx]
    ]
    assert key_diffs == [], f"Python <-> JS normalize_text_key mismatches (first 10): {key_diffs[:10]}"
    assert display_diffs == [], (
        f"Python <-> JS normalize_display_text mismatches (first 10): {display_diffs[:10]}"
    )

    # Explicit semantic checks on tricky Unicode & whitespace invariants:
    assert normalize_text_key("Word\ufeffWord") == "word\ufeffword"
    assert normalize_text_key("GROßMARKT") == "großmarkt"
    assert normalize_text_key(unicodedata.normalize("NFD", "  Café\t\u00a0Bistro ")) == "café bistro"
    assert normalize_display_text(unicodedata.normalize("NFD", "  Café\t\u00a0Bistro ")) == "Café Bistro"
    for cp in EXPECTED_WHITESPACE_CODEPOINTS:
        assert normalize_text_key(f"{chr(cp)}Alpha{chr(cp)}{chr(cp)}Beta{chr(cp)}") == "alpha beta"


def test_sqlite_wc_lower_autocomplete_payee_rules_and_portfolio_dup_use_text_key(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "text_key_contracts.db"
    connection.init_database(db_path)

    with connection.get_db_connection(db_path=db_path, write=False) as conn:
        assert conn.execute("SELECT EB_LOWER(?)", ("  Cafe\u0301\t\u00a0Bistro  ",)).fetchone()[0] == "café bistro"
        assert conn.execute("SELECT EB_LOWER(?)", (None,)).fetchone()[0] == ""
        assert conn.execute("SELECT EB_LOWER(?)", (0,)).fetchone()[0] == ""

    acct = accounts_and_portfolios.create_account("Checking", "checking", db_path=db_path)
    transactions.create_transaction(
        acct["id"],
        "2025-04-12",
        "Whole Foods Market",
        -42.50,
        tx_type="cash_out",
        category="groceries",
        db_path=db_path,
    )
    for variant in (
        "Whole\u00a0Foods\u00a0Market",
        "\tWhole\t\tFoods\nMarket ",
        "  WHOLE   FOODS    MARKET  ",
    ):
        hits = categories_and_payees.list_payee_autocomplete_suggestions(
            db_path=db_path, query=variant
        )
        assert any(h["payee"] == "Whole Foods Market" for h in hits), f"Missed autocomplete for {variant!r}"

    nfd_display = unicodedata.normalize("NFD", "  Café\t\u00a0du   Monde  ")
    rule = categories_and_payees.upsert_payee_rule(
        nfd_display,
        "dining",
        normalized_payee=nfd_display,
        match_mode="exact",
        db_path=db_path,
    )
    assert rule["match_pattern"] == "café du monde"
    assert rule["normalized_payee"] == "Café du Monde"
    assert unicodedata.is_normalized("NFC", rule["normalized_payee"])

    updated = categories_and_payees.update_payee_rule(
        int(rule["id"]),
        {"normalized_payee": unicodedata.normalize("NFD", " \tBoulangerie\u00a0Étoile  ")},
        db_path=db_path,
    )
    assert updated["normalized_payee"] == "Boulangerie Étoile"

    accounts_and_portfolios.create_portfolio("My Plan", db_path=db_path)
    with pytest.raises(ValueError, match="already exists"):
        accounts_and_portfolios.create_portfolio("  My  \t Plan ", db_path=db_path)


def test_csv_preview_autolearn_autocomplete_and_backup_merge_text_key_parity(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "text_key_seams.db"
    connection.init_database(db_path)

    # 1. CSV preview vs. import account-name resolution on NFD + doubled spaces
    acct = accounts_and_portfolios.create_account("Café Checking", "checking", db_path=db_path)
    nfd_double_space_acct = unicodedata.normalize("NFD", "Café  Checking")
    csv_text = (
        "Date,Payee,Amount,Account\n"
        f"2025-05-01,Corner Bakery,-14.25,{nfd_double_space_acct}\n"
    )
    preview = inspect_csv_headers_and_preview(csv_text, db_path=db_path)
    assert preview["valid"] is True
    assert preview["accounts_to_create"] == []
    assert preview["preview_rows"][0]["will_create_account"] is False
    assert preview["preview_rows"][0]["resolved_account_id"] == acct["id"]

    imp = import_csv_transactions(None, csv_text, db_path=db_path)
    assert imp["accounts_created"] == []
    assert imp["target_account_ids"] == [acct["id"]]

    # 2. Auto-learned payee rules and autocomplete dedup on NFD register rows + Turkish İ
    nfd_bistro = unicodedata.normalize("NFD", "Café Bistro")
    transactions.create_transaction(
        acct["id"],
        "2025-05-02",
        nfd_bistro,
        -28.00,
        tx_type="cash_out",
        category="dining",
        db_path=db_path,
    )
    rules = categories_and_payees.list_payee_rules(db_path=db_path)
    bistro_rule = next(r for r in rules if r["match_pattern"] == "café bistro")
    assert bistro_rule["normalized_payee"] == "Café Bistro"
    assert unicodedata.is_normalized("NFC", bistro_rule["normalized_payee"])

    categories_and_payees.upsert_payee_rule(
        "İSTANBUL MARKET",
        "groceries",
        normalized_payee="",
        match_mode="exact",
        db_path=db_path,
    )
    ac_all = categories_and_payees.list_payee_autocomplete_suggestions(db_path=db_path)
    bistro_hits = [s for s in ac_all if normalize_text_key(s["payee"]) == "café bistro"]
    assert len(bistro_hits) == 1
    assert bistro_hits[0]["tx_count"] == 1
    for item in ac_all:
        assert unicodedata.is_normalized("NFC", item["payee"])

    # 3. Backup merge & replace deduplication on NFD / whitespace variants
    exported = backup_io.export_backup_dict(db_path=db_path)
    nfd_backup = json.loads(json.dumps(exported))
    nfd_backup["tables"]["accounts"][0]["name"] = nfd_double_space_acct
    nfd_backup["tables"]["payee_rules"] = [
        {
            "match_pattern": unicodedata.normalize("NFD", "  café\t bistro "),
            "normalized_payee": nfd_bistro,
            "category": "dining",
            "match_mode": "contains",
            "source": "manual",
        }
    ]
    merge_res = backup_io.import_backup_dict(nfd_backup, import_mode="merge", db_path=db_path)
    assert merge_res["accounts"] == 0
    assert len(accounts_and_portfolios.list_accounts(db_path=db_path)) == 1
    bistro_rules_after = [
        r
        for r in categories_and_payees.list_payee_rules(db_path=db_path)
        if r["match_pattern"] == "café bistro"
    ]
    assert len(bistro_rules_after) == 1

    dup_replace = json.loads(json.dumps(exported))
    dup_replace["tables"]["payee_rules"] = [
        {
            "match_pattern": "Café Bistro",
            "normalized_payee": "Café Bistro",
            "category": "dining",
            "match_mode": "exact",
            "source": "manual",
        },
        {
            "match_pattern": unicodedata.normalize("NFD", "  café   bistro "),
            "normalized_payee": "Café Bistro",
            "category": "groceries",
            "match_mode": "exact",
            "source": "manual",
        },
    ]
    with pytest.raises(ValueError, match="Duplicate payee_rules match_pattern"):
        backup_io.import_backup_dict(dup_replace, import_mode="replace", db_path=db_path)
