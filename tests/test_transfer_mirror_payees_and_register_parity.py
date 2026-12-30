"""
Milestone 4 (v0.8.0 RC Wave 4) Regression & Oracle Tests.

Covers `A-4`, `A-19`, `A-20`, `A-21`, `B-5`, `B-6`, and `B-7`.
"""

from datetime import date
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time
import urllib.request

import pytest
import uvicorn

from tests._gui_dom_harness import _run_node_gui_scenario, live_gui_server  # noqa: F401
from tests.e2e._cdp_helper import _free_port, find_chrome_binary
from ebenezer import database
from ebenezer.db.cashflow_telemetry import (
    _build_calendar_month_windows,
    _build_calendar_quarter_windows,
)
from ebenezer.db.categories_and_payees import (
    infer_standard_expense_category_and_tier,
    normalize_transfer_mirror_payee,
)
from ebenezer.main import app
from ebenezer.moneydance_import import convert_moneydance_to_backup_dict
from ebenezer.quicken_import import convert_quicken_to_backup_dict, preview_quicken_import_text

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# A-4: Paired-Transfer Mirror Payees, Formatter & Sample Fixtures
# ---------------------------------------------------------------------------


def test_a4_normalize_transfer_mirror_payee_helper_unit() -> None:
    assert normalize_transfer_mirror_payee("", "Joint Checking") == "Transfer — Joint Checking"
    assert normalize_transfer_mirror_payee("   ", "Joint Checking") == "Transfer — Joint Checking"
    assert normalize_transfer_mirror_payee("Transfer", "Joint Checking") == "Transfer — Joint Checking"
    assert normalize_transfer_mirror_payee("Account Transfer", "Joint Checking") == "Transfer — Joint Checking"
    assert normalize_transfer_mirror_payee("Transfer -> Savings", "Joint Checking") == "Transfer — Joint Checking"
    assert normalize_transfer_mirror_payee("Transfer <- Checking", "Savings") == "Transfer — Savings"
    assert normalize_transfer_mirror_payee("Transfer to Emergency Reserve", "Joint Checking") == "Transfer — Joint Checking"
    assert normalize_transfer_mirror_payee("Transfer from Joint Checking", "Savings") == "Transfer — Savings"
    assert normalize_transfer_mirror_payee("Transfer — High-Yield Reserve", "Joint Checking") == "Transfer — Joint Checking"
    assert normalize_transfer_mirror_payee("Quarterly Bridge Transfer to Checking", "Joint Taxable Bridge") == "Transfer — Joint Taxable Bridge"
    assert normalize_transfer_mirror_payee("Payroll Sweep -> Savings", "Checking") == "Transfer — Checking"
    assert normalize_transfer_mirror_payee("2026 RMD Distribution", "Beneficiary IRA") == "2026 RMD Distribution"
    assert normalize_transfer_mirror_payee("TransferTool Payment", "Checking") == "TransferTool Payment"
    assert normalize_transfer_mirror_payee("Transfer", "") == "Transfer"

    # Linear-time O(n) guard against polynomial ReDoS inputs flagged by CodeQL
    t0 = time.perf_counter()
    assert infer_standard_expense_category_and_tier("Home: Property Tax") == ("property_tax", "essential")
    assert infer_standard_expense_category_and_tier("Real Estate Taxes") == ("property_tax", "essential")
    assert infer_standard_expense_category_and_tier("prop " * 25000 + "insurance") == ("insurance", "essential")
    assert normalize_transfer_mirror_payee("Transfer —" + (" " * 100000), "Checking") == "Transfer —"
    assert normalize_transfer_mirror_payee("transfer to" + (" " * 100000), "Checking") == "transfer to"
    assert (time.perf_counter() - t0) < 0.25


def test_a4_quicken_moneydance_and_transaction_crud_mirror_payees(tmp_path: Path) -> None:
    # 1. Quicken CSV: unselected source & selected single/split directional transfers
    q_db = tmp_path / "a4_quicken.db"
    database.init_database(q_db)
    csv_text = "\n".join(
        [
            "Split,Date,Account,Num,Payee,Memo/Notes,Category,Tags,Amount",
            ",2026-02-28,Emergency Savings,,Opening Balance,,[Emergency Savings],,5000.00",
            ",2026-03-01,Joint Checking,,Transfer -> Emergency Savings,Reserve funding,[Emergency Savings],,-1500.00",
            ",2026-03-05,Joint Checking,,Quarterly Bridge Transfer to Savings,Split xfer,Split,,-1200.00",
            "S,2026-03-05,Joint Checking,,Quarterly Bridge Transfer to Savings,Leg groceries,Food:Groceries,,-200.00",
            "S,2026-03-05,Joint Checking,,Quarterly Bridge Transfer to Savings,Leg xfer,[Emergency Savings],,-1000.00",
            ",2026-03-10,Joint Checking,,2026 RMD Distribution,Custom label,[Emergency Savings],,-500.00",
            ",2026-03-15,Closed Source,,Transfer to Joint Checking,From unselected,[Joint Checking],,-300.00",
        ]
    )
    q_preview = preview_quicken_import_text(csv_text)
    sel_keys = {
        a["md_id"]
        for a in q_preview["accounts"]
        if a["name"] in ("Joint Checking", "Emergency Savings")
    }
    q_backup = convert_quicken_to_backup_dict(
        csv_text,
        selected_account_ids=sel_keys,
    )
    database.import_backup_dict(q_backup, db_path=q_db)

    with database.get_db_connection(db_path=q_db, write=False) as conn:
        acct_ids = {
            r["name"]: int(r["id"])
            for r in conn.execute("SELECT id, name FROM accounts").fetchall()
        }
        sav_rows = conn.execute(
            "SELECT payee, amount FROM transactions WHERE account_id = ? ORDER BY posted_date ASC, id ASC",
            (acct_ids["Emergency Savings"],),
        ).fetchall()
        sav_payees = [(r["payee"], float(r["amount"])) for r in sav_rows]
        chk_rows = conn.execute(
            "SELECT payee, amount FROM transactions WHERE account_id = ? ORDER BY posted_date ASC, id ASC",
            (acct_ids["Joint Checking"],),
        ).fetchall()
        chk_payees = [(r["payee"], float(r["amount"])) for r in chk_rows]

    assert ("Transfer — Joint Checking", 1500.0) in sav_payees
    assert ("Transfer — Joint Checking", 1000.0) in sav_payees
    assert ("2026 RMD Distribution", 500.0) in sav_payees
    assert all("Transfer ->" not in p and "Transfer to " not in p for p, _ in sav_payees)
    assert ("Transfer — Closed Source", 300.0) in chk_payees

    # 2. Moneydance JSON: Case 1 (inactive parent), Case 2 (active split), Case 2a (security split)
    md_db = tmp_path / "a4_moneydance.db"
    database.init_database(md_db)
    md_doc = {
        "metadata": {"version": "2024.4 (5253)"},
        "all_items": [
            {"obj_type": "curr", "id": "USD", "currid": "USD", "type": "c", "dec": "2", "isbase": "y", "rrate": "1.0"},
            {"obj_type": "curr", "id": "SEC_VTI", "currid": "SEC_VTI", "type": "s", "ticker": "VTI", "name": "Vanguard VTI", "dec": "4"},
            {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
            {"obj_type": "acct", "id": "1", "type": "b", "parentid": "root", "name": "MD Checking", "currid": "USD", "sbal": "0"},
            {"obj_type": "acct", "id": "2", "type": "b", "parentid": "root", "name": "MD Savings", "currid": "USD", "sbal": "0"},
            {"obj_type": "acct", "id": "3", "type": "b", "parentid": "root", "name": "MD Closed", "currid": "USD", "sbal": "0", "is_inactive": "y"},
            {"obj_type": "acct", "id": "4", "type": "v", "parentid": "root", "name": "MD Brokerage", "currid": "USD", "sbal": "0"},
            {"obj_type": "acct", "id": "5", "type": "e", "parentid": "root", "name": "Groceries", "currid": "USD"},
            {"obj_type": "acct", "id": "6", "type": "s", "parentid": "4", "name": "VTI Position", "currid": "SEC_VTI"},
            {
                "obj_type": "txn",
                "id": "tx-c1",
                "acctid": "3",
                "dt": "20260401",
                "desc": "Transfer to MD Savings",
                "0.acctid": "2",
                "0.pamt": "-20000",
                "0.samt": "20000",
                "0.desc": "Transfer to MD Savings",
                "0.splittype": "xfr",
            },
            {
                "obj_type": "txn",
                "id": "tx-c2",
                "acctid": "1",
                "dt": "20260402",
                "desc": "Transfer -> MD Savings",
                "0.acctid": "2",
                "0.pamt": "-50000",
                "0.samt": "50000",
                "0.desc": "Transfer -> MD Savings",
                "0.splittype": "xfr",
                "1.acctid": "5",
                "1.pamt": "-10000",
                "1.samt": "10000",
                "1.desc": "Market",
            },
            {
                "obj_type": "txn",
                "id": "tx-c2a",
                "acctid": "4",
                "dt": "20260403",
                "desc": "Brokerage Transfer -> MD Savings",
                "xfer_type": "xfrtp_misc",
                "0.acctid": "6",
                "0.pamt": "100000",
                "0.samt": "-100",
                "0.desc": "Sell",
                "1.acctid": "2",
                "1.pamt": "-40000",
                "1.samt": "40000",
                "1.desc": "Brokerage Transfer -> MD Savings",
                "1.splittype": "xfr",
            },
        ],
    }
    md_backup = convert_moneydance_to_backup_dict(
        md_doc,
        selected_md_account_ids={"1", "2", "4"},
    )
    database.import_backup_dict(md_backup, db_path=md_db)

    with database.get_db_connection(db_path=md_db, write=False) as conn:
        md_acct_ids = {
            r["name"]: int(r["id"])
            for r in conn.execute("SELECT id, name FROM accounts").fetchall()
        }
        md_sav_rows = conn.execute(
            "SELECT payee, amount FROM transactions WHERE account_id = ? ORDER BY posted_date ASC, id ASC",
            (md_acct_ids["MD Savings"],),
        ).fetchall()
        md_sav_payees = [(r["payee"], float(r["amount"])) for r in md_sav_rows]

    assert ("Transfer — MD Closed", 200.0) in md_sav_payees
    assert ("Transfer — MD Checking", 500.0) in md_sav_payees
    assert ("Transfer — MD Brokerage", 400.0) in md_sav_payees

    # 3. Direct create_transaction + update_transaction (1-to-1 and split)
    crud_db = tmp_path / "a4_crud.db"
    database.init_database(crud_db)
    chk = database.create_account("Direct Checking", "checking", db_path=crud_db)
    sav = database.create_account("Direct Savings", "savings", db_path=crud_db)
    def _get_tx_payee(db_file: Path, row_id: int) -> str:
        with database.get_db_connection(db_path=db_file, write=False) as c:
            row = c.execute("SELECT payee FROM transactions WHERE id = ?", (int(row_id),)).fetchone()
            assert row is not None
            return str(row["payee"])

    t1 = database.create_transaction(
        account_id=chk["id"],
        posted_date="2026-05-01",
        tx_type="transfer",
        payee="Transfer -> Direct Savings",
        amount=-250.0,
        transfer_account_id=sav["id"],
        db_path=crud_db,
    )
    assert _get_tx_payee(crud_db, int(t1["transfer_tx_id"])) == "Transfer — Direct Checking"

    t1_upd = database.update_transaction(
        t1["id"],
        {"payee": "Quarterly Bridge Transfer to Direct Savings", "expected_version": t1["version"]},
        db_path=crud_db,
    )
    assert _get_tx_payee(crud_db, int(t1_upd["transfer_tx_id"])) == "Transfer — Direct Checking"

    t_sp = database.create_transaction(
        account_id=chk["id"],
        posted_date="2026-05-05",
        tx_type="cash_out",
        payee="Paycheck Split Transfer to Direct Savings",
        amount=-600.0,
        category="split",
        splits=[
            {"amount": -100.0, "category": "groceries", "memo": "Food"},
            {"amount": -500.0, "category": "transfer", "memo": "Save", "transfer_account_id": sav["id"]},
        ],
        db_path=crud_db,
    )
    sp_mirror_id = int(t_sp["splits"][1]["transfer_tx_id"])
    assert _get_tx_payee(crud_db, sp_mirror_id) == "Transfer — Direct Checking"

    t_sp_upd = database.update_transaction(
        t_sp["id"],
        {"payee": "2026 RMD Distribution", "expected_version": t_sp["version"]},
        db_path=crud_db,
    )
    assert t_sp_upd["payee"] == "2026 RMD Distribution"
    assert _get_tx_payee(crud_db, sp_mirror_id) == "2026 RMD Distribution"


def test_a4_sample_fixtures_and_js_formatter_no_contradiction(
    live_gui_server: str, tmp_path: Path
) -> None:
    for sample_rel in (
        "ebenezer/data/samples/demo_data.json",
        "ebenezer/data/samples/early_retiree_aca_bridge.json",
    ):
        data = json.loads((REPO_ROOT / sample_rel).read_text(encoding="utf-8"))
        payees = [str(tx.get("payee") or "") for tx in data["tables"]["transactions"]]
        assert not any(
            p in ("Transfer to Emergency Reserve", "Transfer to Joint Brokerage", "Quarterly Bridge Transfer to Checking")
            for p in payees
        ), f"Found directional transfer payee in {sample_rel}"

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#accounts");
        const fmt = win.WC.accounts.formatRegisterPayeeAndExtras;
        const cases = {
          dirArrowOut: fmt({ payee: "Transfer -> Emergency Savings", amount: -500, counterpart_account_name: "Emergency Savings" }),
          dirArrowIn: fmt({ payee: "Transfer <- Primary Checking", amount: 500, counterpart_account_name: "Primary Checking" }),
          dirWordIn: fmt({ payee: "Transfer to Emergency Reserve", amount: 2500, counterpart_account_name: "Joint Operating Checking" }),
          bridgeIn: fmt({ payee: "Quarterly Bridge Transfer to Checking", amount: 12000, counterpart_account_name: "Joint Taxable Bridge" }),
          bridgeOut: fmt({ payee: "Quarterly Bridge Transfer to Checking", amount: -12000, counterpart_account_name: "Bridge Checking & Cash Reserve" }),
          customRmdOut: fmt({ payee: "2026 RMD Distribution", amount: -2500, counterpart_account_name: "Etrd Joint 6998" }),
          transferToolOut: fmt({ payee: "TransferTool Payment", amount: -150, counterpart_account_name: "Savings" }),
        };
        process.stdout.write(JSON.stringify({ cases, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    c = res["cases"]
    assert c["dirArrowOut"]["displayPayee"] == "Transfer to Emergency Savings"
    assert c["dirArrowOut"]["descExtra"] == ""
    assert c["dirArrowIn"]["displayPayee"] == "Transfer from Primary Checking"
    assert c["dirArrowIn"]["descExtra"] == ""
    assert c["dirWordIn"]["displayPayee"] == "Transfer from Joint Operating Checking"
    assert c["dirWordIn"]["descExtra"] == ""
    assert c["bridgeIn"]["displayPayee"] == "Quarterly Bridge Transfer"
    assert "← Joint Taxable Bridge" in c["bridgeIn"]["descExtra"]
    assert c["bridgeOut"]["displayPayee"] == "Quarterly Bridge Transfer"
    assert "→ Bridge Checking &amp; Cash Reserve" in c["bridgeOut"]["descExtra"]
    assert c["customRmdOut"]["displayPayee"] == "2026 RMD Distribution"
    assert "→ Etrd Joint 6998" in c["customRmdOut"]["descExtra"]
    assert c["transferToolOut"]["displayPayee"] == "TransferTool Payment"
    assert "→ Savings" in c["transferToolOut"]["descExtra"]


# ---------------------------------------------------------------------------
# A-19: Inline Category Editor Listener Cleanup
# ---------------------------------------------------------------------------


def test_a19_inline_category_edit_listener_cleanup(live_gui_server: str, tmp_path: Path) -> None:
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#accounts");
        await goTab(doc, "accounts");
        const waitFor = async (predicate, timeoutMs = 10000, label = "condition") => {
          const deadline = Date.now() + timeoutMs;
          while (Date.now() < deadline) {
            if (predicate()) return;
            await new Promise((r) => setTimeout(r, 20));
          }
          throw new Error(`Timed out after ${timeoutMs}ms waiting for ${label}`);
        };
        await waitFor(
          () => Boolean(win.WC.accounts.state.REGISTER_QUERY_RESULT),
          10000,
          "win.WC.accounts.state.REGISTER_QUERY_RESULT"
        );

        let activeDocMousedown = 0;
        let activeDocScroll = 0;
        const origAdd = doc.addEventListener.bind(doc);
        const origRemove = doc.removeEventListener.bind(doc);
        const trackedMousedown = new Set();
        const trackedScroll = new Set();

        doc.addEventListener = (type, fn, opts) => {
          if (type === "mousedown" && opts === true && typeof fn === "function") {
            trackedMousedown.add(fn);
            activeDocMousedown = trackedMousedown.size;
          }
          if (type === "scroll" && opts === true && typeof fn === "function") {
            trackedScroll.add(fn);
            activeDocScroll = trackedScroll.size;
          }
          return origAdd(type, fn, opts);
        };
        doc.removeEventListener = (type, fn, opts) => {
          if (type === "mousedown" && opts === true && trackedMousedown.delete(fn)) {
            activeDocMousedown = trackedMousedown.size;
          }
          if (type === "scroll" && opts === true && trackedScroll.delete(fn)) {
            activeDocScroll = trackedScroll.size;
          }
          return origRemove(type, fn, opts);
        };

        const openFirstCategoryEditor = async () => {
          const cell = doc.querySelector('#register-tx-tbody td[data-inline-cell="category"]');
          if (!cell) throw new Error("No inline category cell found");
          cell.click();
          await doc.flush();
          const filterInp = doc.querySelector("input[data-inline-cat-filter]");
          if (!filterInp) throw new Error("Inline category editor did not open");
        };

        const checks = {};
        const runPath = async (name, fn) => {
          await openFirstCategoryEditor();
          const whileOpen = { md: activeDocMousedown, sc: activeDocScroll };
          await fn();
          checks[name] = {
            openedListeners: whileOpen.md >= 1 && whileOpen.sc >= 1,
            leakedMousedown: activeDocMousedown,
            leakedScroll: activeDocScroll,
          };
        };

        await runPath("updateRegisterTableDomOnly", () => {
          win.WC.accounts.updateRegisterTableDomOnly();
        });
        await runPath("renderGrid", () => {
          win.WC.accounts.renderGrid(doc.getElementById("dashboard-grid"), win.WC.state.payload);
        });
        await runPath("onStateUpdated", () => {
          win.WC.getTab("accounts").onStateUpdated({ resetDirtyForms: true, payload: win.WC.state.payload });
        });
        await runPath("resetFilters", () => {
          win.WC.getTab("accounts").resetFilters();
        });

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    for path_name, info in res["checks"].items():
        assert info["openedListeners"] is True, f"{path_name} failed to open inline listeners: {info}"
        assert info["leakedMousedown"] == 0, f"{path_name} leaked mousedown listeners: {info}"
        assert info["leakedScroll"] == 0, f"{path_name} leaked scroll listeners: {info}"


# ---------------------------------------------------------------------------
# A-20: Client-Side vs SQL Register Sort & Filter Parity
# ---------------------------------------------------------------------------


def test_a20_client_side_vs_sql_register_sort_and_filter_parity(
    live_gui_server: str, tmp_path: Path
) -> None:
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#accounts");
        await goTab(doc, "accounts");

        const chk = win.WC.state.payload.widgets.account_registers.accounts.find(
          (a) => a.account_type === "checking"
        );
        const todayIso = win.WC.fmt.todayIsoLocal();
        const postTx = async (body) => {
          const r = await appFetch("/api/transactions", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          });
          if (!r.ok) throw new Error(await r.text());
          return r.json();
        };

        // Same-date entries for ID tie-breaker + raw category key vs label + custom un-ruled category
        await postTx({
          account_id: chk.id,
          posted_date: todayIso,
          tx_type: "cash_out",
          payee: "Zeta Station",
          amount: -45.0,
          category: "auto:fuel",
          memo: "Fuel stop",
        });
        await postTx({
          account_id: chk.id,
          posted_date: todayIso,
          tx_type: "cash_out",
          payee: "Alpha Cafe",
          amount: -12.0,
          category: "dining:coffee",
          memo: "Latte",
        });
        await postTx({
          account_id: chk.id,
          posted_date: todayIso,
          tx_type: "cash_in",
          payee: "IRS Tax Rebate",
          amount: 120.0,
          category: "other_inflow",
          memo: "State rebate",
        });
        await postTx({
          account_id: chk.id,
          posted_date: todayIso,
          tx_type: "cash_out",
          payee: "Multi Vendor",
          amount: -70.0,
          category: "split",
          splits: [
            { amount: -50.0, category: "auto:fuel", memo: "AutoSplitMemo" },
            { amount: -20.0, category: "dining:coffee", memo: "SnackSplitMemo" },
          ],
        });
        await postTx({
          account_id: chk.id,
          posted_date: todayIso,
          tx_type: "cash_out",
          payee: "  \tCafe\u0301\u00a0\u00a0Bistro  ",
          amount: -18.5,
          category: "dining:coffee",
          memo: "Decomposed\u00a0NBSP\tmemo",
        });

        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();

        const st = win.WC.state.payload;
        const allAccts = st.widgets.account_registers.accounts;
        const rawTxs = st.widgets.account_registers.transactions;

        const fetchAllSqlIds = async (qs) => {
          const r = await appFetch(`/api/transactions?limit=5000&include_superseded=false&${qs}`);
          const d = await r.json();
          return d.transactions.map((t) => Number(t.id));
        };

        const sortParity = {};
        for (const [by, dir] of [
          ["date", "asc"],
          ["date", "desc"],
          ["category", "asc"],
          ["category", "desc"],
          ["payee", "asc"],
          ["payee", "desc"],
          ["amount", "asc"],
          ["amount", "desc"],
        ]) {
          win.WC.accounts.state.REGISTER_SORT_BY = by;
          win.WC.accounts.state.REGISTER_SORT_DIR = dir;
          const clientFiltered = win.WC.accounts.filterTransactionsClientSide(rawTxs, allAccts, st, { skipDateFilter: true });
          const clientIds = win.WC.accounts.sortTransactionsClientSide(clientFiltered).map((t) => Number(t.id));
          const sqlIds = await fetchAllSqlIds(`sort_by=${by}&sort_dir=${dir}`);
          sortParity[`${by}_${dir}`] = JSON.stringify(clientIds) === JSON.stringify(sqlIds);
        }

        // Filter parity
        const filterParity = {};
        const checkFilter = async (label, { bucket = "all", search = "" }) => {
          win.WC.accounts.state.SELECTED_REGISTER_ACCOUNT_ID = "all";
          win.WC.accounts.state.SELECTED_REGISTER_CATEGORY = bucket;
          win.WC.accounts.state.SELECTED_EXACT_CATEGORY_KEY = "";
          win.WC.accounts.state.REGISTER_SEARCH_QUERY = search;
          win.WC.accounts.state.REGISTER_SORT_BY = "date";
          win.WC.accounts.state.REGISTER_SORT_DIR = "desc";
          const clientList = win.WC.accounts.sortTransactionsClientSide(
            win.WC.accounts.filterTransactionsClientSide(rawTxs, allAccts, st, { skipDateFilter: true })
          );
          const clientIds = clientList.map((t) => Number(t.id));
          const qs = new URLSearchParams({ sort_by: "date", sort_dir: "desc" });
          if (bucket !== "all") qs.set("bucket", bucket);
          if (search) qs.set("search", search);
          const sqlIds = await fetchAllSqlIds(qs.toString());
          filterParity[label] = {
            equal: JSON.stringify(clientIds) === JSON.stringify(sqlIds),
            hasAutoFuel: clientList.some((t) => t.payee === "Zeta Station"),
            hasAlphaCafe: clientList.some((t) => t.payee === "Alpha Cafe"),
            count: clientIds.length,
          };
        };

        await checkFilter("bucket_essential", { bucket: "essential" });
        await checkFilter("bucket_discretionary", { bucket: "discretionary" });
        await checkFilter("search_raw_cat_other_inflow", { search: "other_inflow" });
        await checkFilter("search_non_sql_label_refund", { search: "Refund" });
        await checkFilter("search_split_memo", { search: "AutoSplitMemo" });
        await checkFilter("search_nfc_collapsed_payee", { search: "  CAFÉ\u00a0\tBISTRO  " });
        await checkFilter("search_multiword_nbsp_memo", { search: "decomposed\t\u00a0memo" });

        process.stdout.write(JSON.stringify({ sortParity, filterParity, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    for k, ok in res["sortParity"].items():
        assert ok is True, f"Sort parity mismatch for {k}"
    assert res["filterParity"]["bucket_essential"]["equal"] is True
    assert res["filterParity"]["bucket_essential"]["hasAutoFuel"] is True
    assert res["filterParity"]["bucket_discretionary"]["equal"] is True
    assert res["filterParity"]["bucket_discretionary"]["hasAlphaCafe"] is True
    assert res["filterParity"]["search_raw_cat_other_inflow"]["equal"] is True
    assert res["filterParity"]["search_raw_cat_other_inflow"]["count"] >= 1
    assert res["filterParity"]["search_non_sql_label_refund"]["equal"] is True
    assert res["filterParity"]["search_split_memo"]["equal"] is True
    assert res["filterParity"]["search_split_memo"]["count"] >= 1
    assert res["filterParity"]["search_nfc_collapsed_payee"]["equal"] is True
    assert res["filterParity"]["search_nfc_collapsed_payee"]["count"] == 1
    assert res["filterParity"]["search_multiword_nbsp_memo"]["equal"] is True
    assert res["filterParity"]["search_multiword_nbsp_memo"]["count"] == 1


# ---------------------------------------------------------------------------
# A-21: Custom-Window Sankey `top_payees` & Prewarm / State Refresh
# ---------------------------------------------------------------------------


def test_a21_custom_sankey_top_payees_backend_and_ui_refresh(
    live_gui_server: str, tmp_path: Path
) -> None:
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#overview");
        const chk = win.WC.state.payload.widgets.account_registers.accounts.find(
          (a) => a.account_type === "checking"
        );
        const postTx = async (body) => {
          const r = await appFetch("/api/transactions", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          });
          if (!r.ok) throw new Error(await r.text());
          return r.json();
        };

        // Use an isolated historical window well outside the last 12 months
        const customStart = "2022-03-01";
        const customEnd = "2022-03-31";
        await postTx({
          account_id: chk.id,
          posted_date: "2022-03-10",
          tx_type: "cash_out",
          payee: "Custom Window Bakery",
          amount: -420.0,
          category: "groceries",
        });
        await postTx({
          account_id: chk.id,
          posted_date: "2022-03-15",
          tx_type: "cash_in",
          payee: "Custom Window Bakery",
          amount: 120.0,
          category: "groceries",
        });
        await postTx({
          account_id: chk.id,
          posted_date: "2022-03-20",
          tx_type: "cash_out",
          payee: "Custom Window CapEx",
          amount: -5000.0,
          category: "capex",
        });

        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();

        // Direct API verification
        const apiSankey = await (await appFetch(`/api/overview/sankey?start_date=${customStart}&end_date=${customEnd}`)).json();

        // UI custom range switch
        let sankeyReqSeen = false;
        fetchHook = async (urlStr) => {
          if (String(urlStr).includes("/api/overview/sankey")) {
            sankeyReqSeen = true;
          }
        };
        const sInp = doc.getElementById("sankey-start-date");
        const eInp = doc.getElementById("sankey-end-date");
        sInp.value = customStart;
        eInp.value = customEnd;
        sInp.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        const waitFor = async (predicate, timeoutMs = 10000, label = "condition") => {
          const deadline = Date.now() + timeoutMs;
          while (Date.now() < deadline) {
            if (predicate()) return;
            await new Promise((r) => setTimeout(r, 20));
          }
          throw new Error(`Timed out after ${timeoutMs}ms waiting for ${label}`);
        };
        await waitFor(() => {
          const curHint = doc.getElementById("overview-top-payees-period-hint")?.textContent || "";
          const curTxt = doc.getElementById("overview-top-payees-tbody")?.textContent || "";
          return (
            sankeyReqSeen &&
            curHint === `${customStart} to ${customEnd}` &&
            curTxt.includes("Custom Window Bakery")
          );
        }, 10000, "custom Sankey top_payees UI update");
        fetchHook = null;

        const tbodyBefore = doc.getElementById("overview-top-payees-tbody")?.textContent || "";
        const hintText = doc.getElementById("overview-top-payees-period-hint")?.textContent || "";

        // Add another entry inside the custom window and call onStateUpdated({ resetDirtyForms: false })
        await postTx({
          account_id: chk.id,
          posted_date: "2022-03-25",
          tx_type: "cash_out",
          payee: "Custom Window Hardware",
          amount: -650.0,
          category: "housing",
        });
        await win.WC.overview.onStateUpdated({ resetDirtyForms: false, payload: win.WC.state.payload });
        await doc.flush();
        const tbodyAfterRefresh = doc.getElementById("overview-top-payees-tbody")?.textContent || "";

        process.stdout.write(JSON.stringify({
          apiTopPayees: apiSankey.top_payees,
          tbodyBefore,
          hintText,
          tbodyAfterRefresh,
          httpErrors,
        }));
        """,
    )
    assert res["httpErrors"] == []
    tp = res["apiTopPayees"]
    assert isinstance(tp, list) and len(tp) == 1
    assert tp[0]["payee"] == "Custom Window Bakery"
    assert tp[0]["spend_dollars"] == pytest.approx(300.0, abs=0.01)
    assert tp[0]["share_of_spend_pct"] == pytest.approx(100.0, abs=0.1)
    assert "Custom Window Bakery" in res["tbodyBefore"]
    assert "Custom Window CapEx" not in res["tbodyBefore"]
    assert res["hintText"] == "2022-03-01 to 2022-03-31"
    assert "Custom Window Hardware" in res["tbodyAfterRefresh"]
    assert "Custom Window Bakery" in res["tbodyAfterRefresh"]


# ---------------------------------------------------------------------------
# B-5: Partial Month/Quarter `MTD`/`QTD` Labels & Bar Date-Range Hover
# ---------------------------------------------------------------------------


def test_b5_partial_month_quarter_labels_and_bar_hover_range(
    live_gui_server: str, tmp_path: Path
) -> None:
    # Mid-month / mid-quarter
    m_mid = _build_calendar_month_windows(date(2026, 11, 15), count=3)
    q_mid = _build_calendar_quarter_windows(date(2026, 11, 15), count=2)
    assert m_mid[-1][1] == "Nov 2026 MTD"
    assert m_mid[-2][1] == "Oct 2026"
    assert q_mid[-1][1] == "Q4 2026 QTD"
    assert q_mid[-2][1] == "Q3 2026"

    # Exact month-end inside partial quarter
    m_eom = _build_calendar_month_windows(date(2026, 11, 30), count=2)
    q_eom = _build_calendar_quarter_windows(date(2026, 11, 30), count=2)
    assert m_eom[-1][1] == "Nov 2026"
    assert q_eom[-1][1] == "Q4 2026 QTD"

    # Exact quarter-end / year-end
    m_ye = _build_calendar_month_windows(date(2026, 12, 31), count=2)
    q_ye = _build_calendar_quarter_windows(date(2026, 12, 31), count=2)
    assert m_ye[-1][1] == "Dec 2026"
    assert q_ye[-1][1] == "Q4 2026"

    # UI hovertemplate & Net Cash Flow customdata check across both bar modes
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#overview");
        const capturedTraces = {};
        const origReact = win.Plotly.react;
        win.Plotly.react = (hostEl, data, layout, config) => {
          if (hostEl && hostEl.id === "overview-cashflow-bars-chart") {
            capturedTraces[win._testBarsMode || "spending"] = data;
          }
          return origReact(hostEl, data, layout, config);
        };

        doc.querySelector('[data-cashflow-view="bars"]').click();
        await doc.flush();
        win._testBarsMode = "income_vs_spend";
        doc.querySelector('[data-cashflow-bars-mode="income_vs_spend"]').click();
        await doc.flush();

        const checkTraces = (traces) =>
          (traces || []).map((tr) => ({
            name: tr.name,
            type: tr.type,
            hasCustomdata: Array.isArray(tr.customdata) && tr.customdata.length > 0,
            firstRange: tr.customdata && tr.customdata[0] ? [tr.customdata[0].start_date, tr.customdata[0].end_date] : null,
            hoverHasRange: String(tr.hovertemplate || "").includes("[%{customdata.start_date} .. %{customdata.end_date}]"),
          }));

        process.stdout.write(JSON.stringify({
          spending: checkTraces(capturedTraces.spending),
          incomeVsSpend: checkTraces(capturedTraces.income_vs_spend),
          httpErrors,
        }));
        """,
    )
    assert res["httpErrors"] == []
    for mode_key in ("spending", "incomeVsSpend"):
        traces = res[mode_key]
        assert len(traces) > 0
        for tr in traces:
            assert tr["hasCustomdata"] is True, f"Missing customdata in {mode_key}: {tr}"
            assert tr["firstRange"] is not None and all(tr["firstRange"]), f"Missing dates in {mode_key}: {tr}"
            assert tr["hoverHasRange"] is True, f"Missing date range in hovertemplate for {mode_key}: {tr}"


# ---------------------------------------------------------------------------
# B-6: `selectAppTab()` & `openLegalPage()` Monotonic `TAB_NAV_SEQ` Guard
# ---------------------------------------------------------------------------


def test_b6_tab_nav_seq_async_race_guard(live_gui_server: str, tmp_path: Path) -> None:
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#settings");
        await goTab(doc, "settings");

        // Register a delayed exit flush on settings
        const origSettings = win.WC.getTab("settings");
        let flushCalls = 0;
        win.WC.registerTab("settings", {
          ...origSettings,
          needsExitFlush: () => true,
          flushPendingAndRecalculate: async () => {
            flushCalls += 1;
            await new Promise((r) => setTimeout(r, 60));
          },
        });

        // Race 1: slow selectAppTab("accounts") overridden mid-flight by selectAppTab("portfolios")
        const pSlow = win.WC.selectAppTab("accounts");
        const pFast = win.WC.selectAppTab("portfolios");
        await Promise.all([pSlow, pFast]);
        await doc.flush();

        const afterTabRace = {
          activeTab: win.WC.state.activeTab,
          hash: win.location.hash,
          hasPortfoliosCard: Boolean(doc.querySelector('[data-widget-id="portfolio_vs_alternatives"]')),
          hasAccountsCard: Boolean(doc.querySelector('[data-widget-id="account_registers"]')),
        };

        // Race 2: switch back to settings, then slow openLegalPage("privacy") overridden by selectAppTab("guides")
        await win.WC.selectAppTab("settings");
        await doc.flush();
        const pLegal = win.WC.legal.openPage("privacy");
        const pGuides = win.WC.selectAppTab("guides");
        await Promise.all([pLegal, pGuides]);
        await doc.flush();

        const afterLegalRace = {
          activeTab: win.WC.state.activeTab,
          activeLegalSlug: win.WC.state.activeLegalSlug,
          hash: win.location.hash,
          hasGuidesPanel: Boolean(doc.getElementById("guides-panel")),
          hasLegalPanelVisible: Boolean(
            doc.getElementById("legal-panel") && !doc.getElementById("legal-panel").hidden
          ),
          flushCalls,
        };

        process.stdout.write(JSON.stringify({ afterTabRace, afterLegalRace, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    r1 = res["afterTabRace"]
    assert r1["activeTab"] == "portfolios"
    assert r1["hash"].lstrip("#") == "portfolios"
    assert r1["hasPortfoliosCard"] is True
    assert r1["hasAccountsCard"] is False

    r2 = res["afterLegalRace"]
    assert r2["activeTab"] == "guides"
    assert r2["activeLegalSlug"] is None
    assert r2["hash"].lstrip("#") == "guides"
    assert r2["hasGuidesPanel"] is True
    assert r2["hasLegalPanelVisible"] is False
    assert r2["flushCalls"] >= 2


# ---------------------------------------------------------------------------
# B-7: Saved Payee Rules Table Single-Box Combobox + Chromium Geometry
# ---------------------------------------------------------------------------


def test_b7_payee_rules_single_box_combobox_dom_and_save(
    live_gui_server: str, tmp_path: Path
) -> None:
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#settings");
        await goTab(doc, "settings");

        const seedResp = await appFetch("/api/payee-rules", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            match_pattern: "wave4-coffee",
            normalized_payee: "Wave4 Coffee",
            category: "essential",
            match_mode: "contains",
            source: "manual",
          }),
        });
        if (!seedResp.ok) throw new Error(await seedResp.text());
        const rule = await seedResp.json();

        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();

        // Check Settings row combobox
        const sRow = doc.querySelector(`#settings-payee-rules-tbody tr[data-payee-rule-row="${rule.id}"]`);
        const sInput = sRow?.querySelector(`input[data-payee-rule-cat-filter="${rule.id}"]`);
        const sSel = sRow?.querySelector(`select[data-payee-rule-cat="${rule.id}"]`);
        const sListbox = sRow?.querySelector('[data-cat-combobox-listbox="true"]');

        // Open Category Rules Dialog and test filtering + Enter commit + Save
        win.WC.ui.openCategoryRulesDialog();
        await doc.flush();
        const dRow = doc.querySelector(`#dialog-payee-rules-tbody tr[data-payee-rule-row="${rule.id}"]`);
        const dInput = dRow?.querySelector(`input[data-payee-rule-cat-filter="${rule.id}"]`);
        const dSel = dRow?.querySelector(`select[data-payee-rule-cat="${rule.id}"]`);
        const dListbox = dRow?.querySelector('[data-cat-combobox-listbox="true"]');

        dInput.focus();
        dInput.value = "Dining";
        dInput.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        dInput.dispatchEvent(new MiniEvent("keydown", { key: "Enter", bubbles: true }));

        const selectedAfterEnter = dSel.value;
        const inputValAfterEnter = dInput.value;

        dRow.querySelector("[data-save-payee-rule]").click();
        await doc.flush();

        const rulesAfterSave = (await (await appFetch("/api/payee-rules")).json()).rules || [];
        const savedRule = rulesAfterSave.find((r) => Number(r.id) === Number(rule.id));

        process.stdout.write(JSON.stringify({
          settingsAttrsOk: Boolean(
            sInput &&
            sInput.getAttribute("data-single-cat-combobox") === "true" &&
            sInput.getAttribute("role") === "combobox" &&
            sSel &&
            sSel.classList.contains("sr-only") &&
            sListbox
          ),
          dialogAttrsOk: Boolean(
            dInput &&
            dInput.getAttribute("data-single-cat-combobox") === "true" &&
            dInput.getAttribute("role") === "combobox" &&
            dSel &&
            dSel.classList.contains("sr-only") &&
            dListbox
          ),
          selectedAfterEnter,
          inputValAfterEnter,
          savedCategory: savedRule ? savedRule.category : null,
          httpErrors,
        }));
        """,
    )
    assert res["httpErrors"] == []
    assert res["settingsAttrsOk"] is True
    assert res["dialogAttrsOk"] is True
    assert res["selectedAfterEnter"] == "dining"
    assert "Dining" in res["inputValAfterEnter"]
    assert res["savedCategory"] == "dining"


@pytest.mark.gui
def test_b7_payee_rules_dialog_chrome_geometry_375_and_1440(
    tmp_db_path: Path, tmp_path: Path
) -> None:
    chrome_bin = find_chrome_binary()
    node_bin = shutil.which("node")
    if not chrome_bin or not node_bin:
        pytest.skip("Headless Google Chrome or Node.js is not available in this environment.")

    # Seed payee rules so #dialog-payee-rules-tbody is populated
    database.upsert_payee_rule(
        match_pattern="trader joes",
        normalized_payee="Trader Joe's",
        category="groceries",
        db_path=tmp_db_path,
    )
    database.upsert_payee_rule(
        match_pattern="blue bottle",
        normalized_payee="Blue Bottle Coffee",
        category="dining",
        db_path=tmp_db_path,
    )

    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    app_url = f"http://127.0.0.1:{port}/"
    srv_deadline = time.monotonic() + 15.0
    while time.monotonic() < srv_deadline:
        try:
            with urllib.request.urlopen(f"{app_url}api/state/revision", timeout=0.5):
                break
        except Exception:
            time.sleep(0.1)
    else:
        server.should_exit = True
        srv_thread.join(timeout=5.0)
        raise RuntimeError(f"Uvicorn test server failed to become ready on {app_url}")

    cdp_port = _free_port()
    user_data_dir = tmp_path / "chrome_profile_b7"
    user_data_dir.mkdir(parents=True, exist_ok=True)
    chrome_proc = subprocess.Popen(
        [
            chrome_bin,
            "--headless=new",
            f"--remote-debugging-port={cdp_port}",
            "--remote-allow-origins=*",
            f"--user-data-dir={user_data_dir}",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-gpu",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        ws_url = None
        cdp_deadline = time.monotonic() + 15.0
        while time.monotonic() < cdp_deadline:
            try:
                raw = urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=0.5).read()
                targets = json.loads(raw)
                if targets and targets[0].get("webSocketDebuggerUrl"):
                    ws_url = targets[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.1)
        assert ws_url, "Failed to attach to headless Chrome DevTools WebSocket"

        audit_js = r"""
const ws = new WebSocket(process.argv[2]);
const appUrl = process.argv[3];
let seq = 1;
const pending = new Map();
ws.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) {
    const { resolve, reject } = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) reject(new Error(JSON.stringify(msg.error)));
    else resolve(msg.result);
  }
};
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = seq++;
  pending.set(id, { resolve, reject });
  ws.send(JSON.stringify({ id, method, params }));
});

ws.onopen = async () => {
  try {
    await send("Page.enable");
    await send("Runtime.enable");
    await send("Network.enable");
    const pageErrors = [];
    const failedRequests = [];
    ws.addEventListener("message", (ev) => {
      const m = JSON.parse(ev.data);
      if (m.method === "Runtime.exceptionThrown") {
        pageErrors.push(m.params?.exceptionDetails?.text || "Runtime exception");
      }
      if (m.method === "Network.responseReceived" && m.params?.response?.status >= 400) {
        failedRequests.push(`${m.params.response.status} ${m.params.response.url}`);
      }
    });

    await send("Emulation.setDeviceMetricsOverride", {
      width: 375, height: 812, deviceScaleFactor: 1, mobile: true,
    });
    const navRes = await send("Page.navigate", { url: appUrl });
    if (navRes?.errorText) {
      throw new Error(`Page.navigate failed: ${navRes.errorText}`);
    }

    const runViewport = async (vpW, vpH) => {
      await send("Emulation.setDeviceMetricsOverride", {
        width: vpW, height: vpH, deviceScaleFactor: 1, mobile: vpW < 600,
      });
      const expr = `(async () => {
        const waitFor = async (predicate, timeoutMs = 15000, label = "condition") => {
          const deadline = Date.now() + timeoutMs;
          while (Date.now() < deadline) {
            if (predicate()) return;
            await new Promise((r) => setTimeout(r, 25));
          }
          throw new Error(\`Timed out after \${timeoutMs}ms waiting for \${label}\`);
        };
        const settleFrames = () =>
          new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

        await waitFor(() => {
          const rules =
            window.WC?.state?.payload?.payee_rules ||
            window.WC?.state?.payload?.widgets?.account_registers?.payee_rules;
          return (
            document.readyState === "complete" &&
            window.innerWidth === ${vpW} &&
            typeof window.WC?.ui?.openCategoryRulesDialog === "function" &&
            Boolean(window.WC?.state?.payload?.widgets?.cash_flow_run_rate) &&
            Array.isArray(rules) &&
            rules.length >= 2
          );
        }, 15000, "window.WC.ui.openCategoryRulesDialog and seeded payee_rules");

        window.WC.ui.openCategoryRulesDialog();
        const dlg = document.getElementById("category-rules-dialog");
        await waitFor(
          () =>
            dlg?.open === true &&
            document.querySelectorAll("#dialog-payee-rules-tbody tr[data-payee-rule-row]").length >= 2,
          10000,
          "#category-rules-dialog open with >= 2 payee rule rows"
        );

        const acc = document.getElementById("dialog-payee-rules-accordion");
        if (acc) acc.open = true;
        await waitFor(() => {
          const inp = document.querySelector("#dialog-payee-rules-tbody input[data-payee-rule-cat-filter]");
          if (!inp) return false;
          const r = inp.getBoundingClientRect();
          return (!acc || acc.open === true) && r.width > 0 && r.height > 0;
        }, 10000, "expanded payee rules accordion and laid-out combobox input");
        await settleFrames();

        const dlgRect = dlg.getBoundingClientRect();
        const rowInp = document.querySelector("#dialog-payee-rules-tbody input[data-payee-rule-cat-filter]");
        const rowWrap = rowInp ? rowInp.closest(".cat-combobox-wrap") : null;
        rowInp.focus();
        rowInp.click();
        await waitFor(() => {
          const l = rowWrap?.querySelector("[data-cat-combobox-listbox]");
          if (!l || l.hidden) return false;
          const lr = l.getBoundingClientRect();
          return lr.width > 0 && lr.height > 0;
        }, 10000, "visible and positioned category combobox listbox");
        await settleFrames();

        const lb = rowWrap.querySelector("[data-cat-combobox-listbox]");
        const inpRect = rowInp.getBoundingClientRect();
        const lbRect = lb.getBoundingClientRect();
        const lbStyle = getComputedStyle(lb);
        const snap = {
          vpW: window.innerWidth,
          vpH: window.innerHeight,
          docOverflow: document.documentElement.scrollWidth > window.innerWidth,
          dlgOpen: dlg.open,
          dlgSw: dlg.scrollWidth,
          dlgCw: dlg.clientWidth,
          dlgLeft: Math.round(dlgRect.left),
          dlgRight: Math.round(dlgRect.right),
          rowCount: document.querySelectorAll("#dialog-payee-rules-tbody tr[data-payee-rule-row]").length,
          inpWidth: Math.round(inpRect.width),
          lbHidden: lb.hidden,
          lbPos: lbStyle.position,
          lbLeft: Math.round(lbRect.left),
          lbRight: Math.round(lbRect.right),
          lbTop: Math.round(lbRect.top),
          lbBottom: Math.round(lbRect.bottom),
        };
        rowInp.blur();
        dlg.close();
        return snap;
      })()`;
      const res = await send("Runtime.evaluate", {
        expression: expr,
        awaitPromise: true,
        returnByValue: true,
      });
      if (res.exceptionDetails) {
        throw new Error(JSON.stringify(res.exceptionDetails));
      }
      return res.result.value;
    };

    const vp375 = await runViewport(375, 812);
    const vp1440 = await runViewport(1440, 960);
    process.stdout.write(JSON.stringify({ vp375, vp1440, pageErrors, failedRequests }));
    ws.close();
    process.exit(0);
  } catch (err) {
    process.stderr.write(String(err.stack || err));
    process.exit(1);
  }
};
"""
        script_path = tmp_path / "b7_chrome_audit.mjs"
        script_path.write_text(audit_js, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(script_path), ws_url, app_url],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"Chrome audit failed: {proc.stderr}\n{proc.stdout}"
        out = json.loads(proc.stdout)
        assert out["pageErrors"] == [], f"Browser JS errors: {out['pageErrors']}"
        assert out["failedRequests"] == [], f"Failed HTTP requests: {out['failedRequests']}"

        for key in ("vp375", "vp1440"):
            vp = out[key]
            assert vp["docOverflow"] is False, f"Page horizontal overflow on {key}: {vp}"
            assert vp["dlgOpen"] is True
            assert vp["rowCount"] >= 2
            assert vp["dlgSw"] <= vp["dlgCw"], f"Dialog horizontal overflow on {key}: {vp}"
            assert vp["dlgLeft"] >= 0 and vp["dlgRight"] <= vp["vpW"]
            assert vp["inpWidth"] >= 140, f"Combobox squished too narrow on {key}: {vp}"
            assert vp["lbHidden"] is False
            assert vp["lbPos"] == "fixed"
            assert vp["lbLeft"] >= 0 and vp["lbRight"] <= vp["vpW"], f"Listbox clipped horizontally on {key}: {vp}"
            assert vp["lbTop"] >= 0 and vp["lbBottom"] <= vp["vpH"], f"Listbox clipped vertically on {key}: {vp}"
    finally:
        chrome_proc.terminate()
        server.should_exit = True
        chrome_proc.wait(timeout=10)
        srv_thread.join(timeout=10)


def test_wave1_strategy_selector_and_sankey_parent_rollup_js_sql_parity(
    live_gui_server: str, tmp_path: Path
) -> None:
    """
    Verifies Wave 1 Items 1 & 4 across the live JS client + SQLite backend:
      1. `Portfolios` `#strategy-selector-select` shows `Custom sleeves`, persists `strategy_source`
         across `Save target strategy` + `refreshDashboard`, resets live to `Custom sleeves` (`""`) on
         inline sleeve edits, and auto-matches saved/preset sleeve signatures when `strategy_source` is `""`.
      2. `Overview` Cash Flow Sankey defaults to `Top-level` (`[data-sankey-cat-level="top"]`), renders
         `<br>Subcategories:` in `hover_note`, toggles cleanly to `Subcategories`, and drills rolled-up
         parent categories via `period:start|end|parent:<key>`.
      3. 1-to-1 SQL (`GET /api/transactions?category=parent:insurance`) vs. JS `filterTransactionsClientSide`
         parity across root, child, prefix-decoy, and split rows, plus `Category: Insurance (all)` `<select>`
         option clearing cleanly on category change or `Clear filter ✕`.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#overview");

        const chk = win.WC.state.payload.widgets.account_registers.accounts.find(
          (a) => a.account_type === "checking"
        );
        const todayIso = win.WC.fmt.todayIsoLocal();
        const postTx = async (body) => {
          const r = await appFetch("/api/transactions", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          });
          if (!r.ok) throw new Error(await r.text());
          return r.json();
        };

        await postTx({
          account_id: chk.id,
          posted_date: todayIso,
          tx_type: "cash_out",
          payee: "Root Umbrella Insurer",
          amount: -320.0,
          category: "insurance",
        });
        await postTx({
          account_id: chk.id,
          posted_date: todayIso,
          tx_type: "cash_out",
          payee: "Medical Plan Co",
          amount: -1450.0,
          category: "insurance:medical",
        });
        await postTx({
          account_id: chk.id,
          posted_date: todayIso,
          tx_type: "cash_out",
          payee: "Auto Mutual",
          amount: -680.0,
          category: "insurance:auto",
        });
        await postTx({
          account_id: chk.id,
          posted_date: todayIso,
          tx_type: "cash_out",
          payee: "Insurances Decoy Vendor",
          amount: -95.0,
          category: "insurances",
        });
        await postTx({
          account_id: chk.id,
          posted_date: todayIso,
          tx_type: "cash_out",
          payee: "Split Insurance Vendor",
          amount: -260.0,
          category: "split",
          splits: [
            { amount: -160.0, category: "insurance:dental", memo: "Dental" },
            { amount: -100.0, category: "groceries", memo: "Groceries" },
          ],
        });

        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();

        // --- Part B: Overview Sankey Top-level | Subcategories toggle & hover ---
        await goTab(doc, "overview");
        const topBtn = doc.querySelector('[data-sankey-cat-level="top"]');
        const subBtn = doc.querySelector('[data-sankey-cat-level="sub"]');
        const sankeyHost = doc.getElementById("overview-sankey-chart");
        const topDefaultActive =
          Boolean(topBtn && subBtn) &&
          topBtn.classList.contains("is-active") &&
          topBtn.getAttribute("aria-pressed") === "true" &&
          subBtn.getAttribute("aria-pressed") === "false";

        const latestSankeyTrace = () => {
          const calls = (win._plotlyCalls || []).filter(
            (c) => c && c.hostId === "overview-sankey-chart"
          );
          return calls.length > 0 ? calls[calls.length - 1].traces?.[0] || null : null;
        };

        const topTrace = latestSankeyTrace();
        const insLinkTop = (topTrace?.link?.customdata || []).find(
          (cd) => cd && cd.filter_category === "parent:insurance"
        );
        const topHasSubcatHover = Boolean(
          insLinkTop &&
            String(insLinkTop.hover_note || "").includes("<br>Subcategories:") &&
            String(insLinkTop.hover_note || "").includes("Insurance: Medical")
        );

        subBtn.click();
        await doc.flush();
        const subActiveAfterClick =
          subBtn.classList.contains("is-active") &&
          subBtn.getAttribute("aria-pressed") === "true" &&
          topBtn.getAttribute("aria-pressed") === "false";
        const subTrace = latestSankeyTrace();
        const subHasExactChild = (subTrace?.link?.customdata || []).some(
          (cd) => cd && cd.filter_category === "insurance:medical"
        );

        // Drill into `parent:insurance` and verify SQL <-> JS parity + Category `<select>` UX
        await win.WC.ui.drillToRegisterFilter("parent:insurance");
        await doc.flush();

        const catFilterSel = doc.getElementById("register-category-filter");
        const parentOptEl = catFilterSel?.querySelector('option[value="parent:insurance"]');
        const parentOptLabel = parentOptEl ? parentOptEl.textContent : "";
        const selectedRegCatAfterDrill = catFilterSel ? catFilterSel.value : "";

        const st = win.WC.state.payload;
        const allAccts = st.widgets.account_registers.accounts;
        const rawTxs = st.widgets.account_registers.transactions;
        const clientParentIds = win.WC.accounts
          .sortTransactionsClientSide(
            win.WC.accounts.filterTransactionsClientSide(rawTxs, allAccts, st, {
              skipDateFilter: false,
            })
          )
          .map((t) => Number(t.id));

        const sqlParentRes = await appFetch(
          `/api/transactions?limit=5000&include_superseded=false&include_closed=false&start_date=${encodeURIComponent(
            win.WC.accounts.state.REGISTER_START_DATE
          )}&category=parent:insurance&sort_by=date&sort_dir=desc`
        );
        const sqlParentJson = await sqlParentRes.json();
        const sqlParentIds = sqlParentJson.transactions.map((t) => Number(t.id));
        const sqlJsParentParity =
          clientParentIds.length >= 4 &&
          JSON.stringify(clientParentIds) === JSON.stringify(sqlParentIds) &&
          !sqlParentJson.transactions.some((t) => t.payee === "Insurances Decoy Vendor");

        // Switching to another category removes the temporary `parent:insurance` option cleanly
        catFilterSel.value = "exact:groceries";
        catFilterSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        const parentOptClearedOnChange =
          doc.getElementById("register-category-filter")?.querySelector('option[value^="parent:"]') ===
          null;

        // Period drill with `parent:insurance` + Clear filter ✕ reset
        await win.WC.ui.drillToRegisterFilter(`period:2020-01-01|${todayIso}|parent:insurance`);
        await doc.flush();
        const periodDrillSelectedParent =
          doc.getElementById("register-category-filter")?.value === "parent:insurance";
        doc.getElementById("btn-reset-register-filter").click();
        await doc.flush();
        const parentClearedOnReset =
          doc.getElementById("register-category-filter")?.value === "all" &&
          doc.getElementById("register-category-filter")?.querySelector('option[value^="parent:"]') ===
            null;

        // --- Part A: Portfolios `#strategy-selector-select` Custom sleeves + persistence ---
        await goTab(doc, "portfolios");
        const stratAcc = doc.getElementById("portfolio-strategy-accordion");
        if (stratAcc && !stratAcc.open) {
          stratAcc.querySelector("summary").click();
          await doc.flush();
        }
        let stratSel = doc.getElementById("strategy-selector-select");
        const customOptionLabel = stratSel?.querySelector('option[value=""]')?.textContent || "";

        // Select preset, save, refreshDashboard, and confirm selector keeps `preset:classic_60_40_bh`
        stratSel.value = "preset:classic_60_40_bh";
        stratSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        doc.getElementById("btn-save-portfolio-strategy").click();
        await doc.flush();

        stratSel = doc.getElementById("strategy-selector-select");
        const persistedPresetAfterSave = stratSel?.value === "preset:classic_60_40_bh";

        // Manual sleeve weight edit resets selector live to "" (`Custom sleeves`) without losing focus
        const wtInput = doc.querySelector('#strategy-sleeves-tbody input[data-sleeve-field="target_weight_pct"]');
        wtInput.value = "55";
        wtInput.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        await doc.flush();
        const resetToCustomOnManualEdit =
          doc.getElementById("strategy-selector-select")?.value === "";

        // If backend `strategy_source` is `""` while sleeves match `preset:sp500_bh`, selector infers `preset:sp500_bh`
        await appFetch("/api/portfolios/primary/strategy", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sleeves: [{ ticker: "SPY", target_weight_pct: 100, trend_rule: "none" }],
            strategy_source: "",
          }),
        });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();
        const inferredPresetFromSignature =
          doc.getElementById("strategy-selector-select")?.value === "preset:sp500_bh";

        process.stdout.write(
          JSON.stringify({
            httpErrors,
            topDefaultActive,
            topHasSubcatHover,
            subActiveAfterClick,
            subHasExactChild,
            parentOptLabel,
            selectedRegCatAfterDrill,
            sqlJsParentParity,
            parentOptClearedOnChange,
            periodDrillSelectedParent,
            parentClearedOnReset,
            customOptionLabel,
            persistedPresetAfterSave,
            resetToCustomOnManualEdit,
            inferredPresetFromSignature,
          })
        );
        """,
    )
    assert res["httpErrors"] == []
    assert res["topDefaultActive"] is True
    assert res["topHasSubcatHover"] is True
    assert res["subActiveAfterClick"] is True
    assert res["subHasExactChild"] is True
    assert res["parentOptLabel"] == "Category: Insurance (all)"
    assert res["selectedRegCatAfterDrill"] == "parent:insurance"
    assert res["sqlJsParentParity"] is True
    assert res["parentOptClearedOnChange"] is True
    assert res["periodDrillSelectedParent"] is True
    assert res["parentClearedOnReset"] is True
    assert res["customOptionLabel"] == "Custom sleeves"
    assert res["persistedPresetAfterSave"] is True
    assert res["resetToCustomOnManualEdit"] is True
    assert res["inferredPresetFromSignature"] is True

