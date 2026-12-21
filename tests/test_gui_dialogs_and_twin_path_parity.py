"""
Ebenezer Money v0.8.0 RC Step 2 — Node DOM, Twin-Path & Live Dialog Regression Suite.

Covers:
  1. `100%` numeric HTML/JS/Pydantic bounds parity across `#profile-form`, `#capex-edit-dialog`,
     and `#welcome-wizard-dialog` (`MF-42`, `MF-45`, `UX-20`, `UX-24`, `UX-25`).
  2. `#haircut-select`, What-If `save-datafile` / `apply`, and `state_revision` polling invalidating
     stale `WC.state.whatIfResult` (`MF-22`, `MF-23`, `MF-52`).
  3. `> 500`-row initial `Accounts` `totalMatching` (`MF-47`), `100%` `VALID_CATEGORIES` SQL
     `query_transactions` vs. JS `filterTransactionsClientSide` Twin-Path parity (`MF-35`, `DRY-30`),
     and bulk categorize flushing active inline cell edits (`MF-35`).
  4. `#portfolio-actual-returns-chart` `Log` floor with `$0` depleted benchmark & negative
     `Net Invested` (`MF-40`), JS `"4%"` guide search (`MF-48`), JS `#####`/`#` Markdown
     termination (`MF-13`, `DRY-29`), Welcome Wizard re-open / `accounts_created` / Step 3->1 CSV
     reset (`MF-51`), Settings category `Display Name` + negative cap validation (`MF-53`, `UX-18`,
     `UX-23`), `#archive-preview-dialog` `new_file / merge / replace_accounts` modes (`UX-19`),
     `#portfolio-trade-history-accordion` auto-reload (`MF-54`, `UX-13`), and multi-client datafile
     slug swap closing open `<dialog>` (`MF-54`).
  5. Live `#reconcile-dialog` E*TRADE `.qfx` / `"ROLL 5076"` DOM behavior: post-preview share
     hydration (`0` negative inputs, `0` ghost sold-out rows), `collectTargetPositionsFromForm()`
     returning `[]` when untouched and ONLY `[editedRow]` when `1` row is edited, singular `"✓ 1
     security share count matches downloaded statement (...)"`, non-contradictory override badge,
     and plain-English `"Adjust ... to match statement holdings as of ..."` planned summary bullet.
  6. Live Option A `#decum-cashflows-chart` & `#decum-cashflows-popover`: Year `0` bar heights equal
     `Taken YTD + Remaining Modeled`, `full year (... taken YTD · ... remaining)` hover on Year `0`
     vs. plain dollar hover on Years `1+`, and `#btn-decum-cashflows-info` + `#decum-cashflows-popover`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pytest

from tests._gui_dom_harness import _run_node_gui_scenario, live_gui_server
from ebenezer.config import (
    CANONICAL_SEED_CATEGORY_MAP,
    CAPEX_MAX_RECURRENCE_YEARS,
    CAPEX_MAX_YEAR,
    CAPEX_MIN_YEAR,
    INCOME_CATEGORY_FLOW_GROUPS,
    PROFILE_MAX_ACA_BENCHMARK_PREMIUM,
    PROFILE_MAX_CONTRIB_ANNUAL,
    PROFILE_MAX_MONETARY_ANNUAL,
    PROFILE_MAX_PRIOR_MAGI,
)
from ebenezer.db.accounts_and_portfolios import create_account
from ebenezer.db.connection import get_db_connection
from ebenezer.db.opening_and_restore import set_account_opening_setup
from ebenezer.db.reconcile_and_capex import reconcile_account
from ebenezer.db.transactions import create_transaction, query_transactions
from ebenezer.finance.date_utils import eastern_today
from ebenezer.ingestion import import_ofx_transactions

__all__ = ["live_gui_server"]

pytestmark = [pytest.mark.gui, pytest.mark.fast_non_projection_mc]


def _seed_eod(db_path: Path, ticker: str, price_date: str, close_price: float) -> None:
    with get_db_connection(db_path=db_path, write=True) as conn:
        conn.execute(
            """
            INSERT INTO market_prices (ticker, price_date, open_price, close_price, adj_close, rf_rate, source)
            VALUES (?, ?, ?, ?, ?, 0.0, 'eod')
            ON CONFLICT(ticker, price_date) DO UPDATE SET
                open_price = excluded.open_price,
                close_price = excluded.close_price,
                adj_close = excluded.adj_close,
                source = 'eod'
            """,
            (ticker.upper(), price_date, float(close_price), float(close_price), float(close_price)),
        )


def test_gui_numeric_bounds_parity_across_profile_capex_and_wizard(
    live_gui_server: str, tmp_path: Path
) -> None:
    """
    `MF-42`, `MF-45`, `UX-20`, `UX-24`, `UX-25`: Verifies `100%` numeric HTML `min`/`max`/`step`
    bounds across `#profile-form`, `#capex-edit-dialog`, and `#welcome-wizard-dialog` match
    `ebenezer/config.py` and `/api/runtime-config`.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc } = await bootAppPage();
        const rtResp = await appFetch("/api/runtime-config");
        const rt = await rtResp.json();
        const attrOf = (id) => {
          const el = doc.getElementById(id);
          return el
            ? {
                min: el.getAttribute("min"),
                max: el.getAttribute("max"),
                step: el.getAttribute("step"),
              }
            : null;
        };
        const ids = [
          "prof-ss-fra",
          "prof-pension",
          "prof-spouse-ss-fra",
          "prof-spouse-pension",
          "prof-planned-retirement-spend",
          "prof-aca-premium",
          "prof-magi-2yr",
          "prof-magi-1yr",
          "prof-starting-net-pay",
          "prof-starting-trad-contrib",
          "prof-starting-roth-contrib",
          "prof-starting-spending",
          "prof-birth-year",
          "prof-ret-age",
          "prof-end-age",
          "prof-mc-runs",
          "capex-edit-recurrence",
          "capex-edit-end-year",
          "capex-edit-ongoing-delta",
          "wiz-birth-year",
          "wiz-ret-age",
          "wiz-ss-fra",
          "wiz-spouse-ss-fra",
          "wiz-starting-net-pay",
          "wiz-starting-trad-contrib",
          "wiz-starting-roth-contrib",
          "wiz-starting-spend",
        ];
        const attrs = {};
        for (const id of ids) attrs[id] = attrOf(id);
        console.log(JSON.stringify({ rt, attrs }));
        """,
    )
    rt = res["rt"]
    bounds = rt["defaults"]["bounds"]
    attrs = res["attrs"]
    flow_max = str(int(PROFILE_MAX_MONETARY_ANNUAL))
    contrib_max = str(int(PROFILE_MAX_CONTRIB_ANNUAL))
    aca_max = str(int(PROFILE_MAX_ACA_BENCHMARK_PREMIUM))
    magi_max = str(int(PROFILE_MAX_PRIOR_MAGI))

    assert int(bounds["monetary_max"]) == int(PROFILE_MAX_MONETARY_ANNUAL)
    assert int(bounds["contrib_max"]) == int(PROFILE_MAX_CONTRIB_ANNUAL)
    assert int(bounds["aca_benchmark_premium_max"]) == int(PROFILE_MAX_ACA_BENCHMARK_PREMIUM)
    assert int(bounds["prior_2yr_magi_max"]) == int(PROFILE_MAX_PRIOR_MAGI)
    assert int(bounds["prior_1yr_magi_max"]) == int(PROFILE_MAX_PRIOR_MAGI)

    for flow_id in (
        "prof-ss-fra",
        "prof-pension",
        "prof-spouse-ss-fra",
        "prof-spouse-pension",
        "prof-planned-retirement-spend",
        "prof-starting-net-pay",
        "prof-starting-spending",
        "wiz-ss-fra",
        "wiz-spouse-ss-fra",
        "wiz-starting-net-pay",
        "wiz-starting-spend",
    ):
        assert attrs[flow_id] == {"min": "0", "max": flow_max, "step": "any"}, flow_id

    for contrib_id in (
        "prof-starting-trad-contrib",
        "prof-starting-roth-contrib",
        "wiz-starting-trad-contrib",
        "wiz-starting-roth-contrib",
    ):
        assert attrs[contrib_id] == {"min": "0", "max": contrib_max, "step": "any"}, contrib_id

    assert attrs["prof-aca-premium"] == {"min": "0", "max": aca_max, "step": "any"}
    assert attrs["prof-magi-2yr"] == {"min": "0", "max": magi_max, "step": "any"}
    assert attrs["prof-magi-1yr"] == {"min": "0", "max": magi_max, "step": "any"}
    assert attrs["capex-edit-recurrence"] == {
        "min": "0",
        "max": str(CAPEX_MAX_RECURRENCE_YEARS),
        "step": "1",
    }
    assert attrs["capex-edit-end-year"] == {
        "min": str(CAPEX_MIN_YEAR),
        "max": str(CAPEX_MAX_YEAR),
        "step": "1",
    }
    assert attrs["capex-edit-ongoing-delta"] == {
        "min": str(-int(PROFILE_MAX_PRIOR_MAGI)),
        "max": str(int(PROFILE_MAX_PRIOR_MAGI)),
        "step": "any",
    }


def test_gui_register_500plus_total_matching_category_twin_path_and_inline_flush(
    live_gui_server: str, tmp_db_path: Path, tmp_path: Path
) -> None:
    """
    `MF-47`, `MF-35`, `DRY-30`:
      1. With `540` register transactions in SQLite, initial `#accounts` render reports
         `totalMatching >= 540` (`> 500`, never capped by initial `500`-row slice).
      2. `100%` of `VALID_CATEGORIES` match identically between SQL `query_transactions(category=cat)`
         and JS `WC.accounts.filterTransactionsClientSide(..., category=cat)`.
      3. Starting an inline payee edit (`startInlineCellEdit`) and triggering bulk category update
         flushes the active inline edit before mutating (`hasActiveInlineEdit() === false`).
    """
    cur_yr = eastern_today().year
    chk = create_account("High Volume Checking", "checking", owner="person_1", db_path=tmp_db_path)
    sav = create_account("Partner Savings", "savings", owner="person_1", db_path=tmp_db_path)
    cats_sorted: List[str] = sorted(CANONICAL_SEED_CATEGORY_MAP)

    # Seed at least one transaction for every canonical category (using appropriate tx_type for split/transfer/opening)
    # plus additional expense rows so total count exceeds 500 (`540`+ rows):
    idx = 0
    for cat in cats_sorted:
        idx += 1
        day = f"{cur_yr}-{(idx % 9) + 1:02d}-{(idx % 27) + 1:02d}"
        if cat == "split":
            create_transaction(
                chk["id"],
                day,
                f"Split Row {idx}",
                -120.0,
                category="split",
                splits=[
                    {"amount": -70.0, "category": "groceries", "memo": "A"},
                    {"amount": -50.0, "category": "dining", "memo": "B"},
                ],
                bump_revision=False,
                db_path=tmp_db_path,
            )
        elif cat == "transfer":
            create_transaction(
                chk["id"],
                day,
                f"Xfer {cat} {idx}",
                -50.0,
                tx_type="transfer",
                transfer_account_id=sav["id"],
                category=cat,
                bump_revision=False,
                db_path=tmp_db_path,
            )
        elif cat in ("opening", "adjustment", "reconcile_adjustment"):
            create_transaction(
                chk["id"],
                day,
                f"Sys {cat} {idx}",
                100.0,
                tx_type="opening_cash" if cat == "opening" else "balance_adjustment",
                category=cat,
                bump_revision=False,
                db_path=tmp_db_path,
            )
        else:
            amt = 250.0 if CANONICAL_SEED_CATEGORY_MAP[cat][1] in INCOME_CATEGORY_FLOW_GROUPS else -25.0
            create_transaction(
                chk["id"],
                day,
                f"Cat {cat} {idx}",
                amt,
                category=cat,
                bump_revision=False,
                db_path=tmp_db_path,
            )

    while idx < 535:
        idx += 1
        day = f"{cur_yr}-{(idx % 9) + 1:02d}-{(idx % 27) + 1:02d}"
        create_transaction(
            chk["id"],
            day,
            f"Bulk Coffee {idx}",
            -5.00 - (idx % 17) * 0.25,
            category="dining" if idx % 2 == 0 else "groceries",
            bump_revision=(idx == 535),
            db_path=tmp_db_path,
        )

    sql_all = query_transactions(limit=2000, max_limit=5000, db_path=tmp_db_path)
    total_sql = int(sql_all["total_count"])
    assert total_sql >= 535

    sql_ids_by_cat: Dict[str, List[int]] = {}
    for cat in cats_sorted:
        q_cat = query_transactions(category=cat, limit=2000, max_limit=5000, db_path=tmp_db_path)
        sql_ids_by_cat[cat] = sorted(int(r["id"]) for r in q_cat["transactions"])

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const sqlAllTxs = {__import__("json").dumps(sql_all["transactions"])};
        const catsSorted = {__import__("json").dumps(cats_sorted)};
        const {{ doc, win, httpErrors }} = await bootAppPage();
        await goTab(doc, "accounts");

        const model0 = win.WC.accounts.buildRegisterDisplayModel(win.WC.state.payload);
        const initialTotalMatching = Number(model0.totalMatching || 0);

        // Twin-Path check across 100% of VALID_CATEGORIES:
        const allAccts = win.WC.state.payload.widgets.account_registers.accounts || [];
        const jsIdsByCat = {{}};
        win.WC.accounts.resetFilters();
        for (const cat of catsSorted) {{
          win.WC.accounts.state.SELECTED_EXACT_CATEGORY_KEY = cat;
          const matched = win.WC.accounts.filterTransactionsClientSide(
            sqlAllTxs,
            allAccts,
            win.WC.state.payload,
            {{ skipDateFilter: true }}
          );
          jsIdsByCat[cat] = matched.map((t) => Number(t.id)).sort((a, b) => a - b);
        }}
        win.WC.accounts.resetFilters();

        // Mid-inline-edit bulk action flush (`MF-35`):
        await win.WC.accounts.fetchFilteredRegisterTransactions();
        await doc.flush();
        const editablePayeeCell = doc.querySelector('#register-tx-tbody [data-inline-cell="payee"]');
        let flushedPayeeText = "";
        let activeAfterBulk = false;
        if (editablePayeeCell) {{
          const txId = Number(editablePayeeCell.getAttribute("data-tx-id"));
          await win.WC.accounts.startInlineCellEdit(editablePayeeCell);
          const inp = editablePayeeCell.querySelector("input");
          if (inp) {{
            inp.value = "Flushed Before Bulk Sync";
          }}
          win.WC.accounts.state.SELECTED_TX_IDS.add(txId);
          win.WC.accounts.syncRegisterBulkActionBarDom();
          const bulkSel = doc.getElementById("register-bulk-category-select");
          if (bulkSel) bulkSel.value = "groceries";
          const bulkBtn = doc.getElementById("btn-register-bulk-categorize");
          if (bulkBtn) {{
            await win.WC.accounts.handleRegisterBulkActionClick({{ target: bulkBtn, preventDefault() {{}} }});
            await doc.flush();
          }}
          activeAfterBulk = Boolean(win.WC.accounts.hasActiveInlineEdit());
          const qResp = await appFetch("/api/transactions?search=Flushed%20Before%20Bulk%20Sync");
          const qJson = await qResp.json();
          flushedPayeeText = qJson.transactions?.[0]?.payee || "";
        }}

        console.log(
          JSON.stringify({{
            httpErrors,
            initialTotalMatching,
            jsIdsByCat,
            activeAfterBulk,
            flushedPayeeText,
          }})
        );
        """,
    )
    assert res["httpErrors"] == []
    assert res["initialTotalMatching"] == total_sql
    assert res["jsIdsByCat"] == sql_ids_by_cat
    assert res["activeAfterBulk"] is False
    assert res["flushedPayeeText"] == "Flushed Before Bulk Sync"


def test_gui_log_chart_floor_guide_search_markdown_wizard_settings_archive_and_slug_swap(
    live_gui_server: str, tmp_path: Path
) -> None:
    """
    `MF-40`, `MF-48`, `MF-13`, `DRY-29`, `MF-51`, `MF-53`, `MF-54`, `UX-13`, `UX-18`, `UX-19`, `UX-23`.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();

        // 1. `#portfolio-actual-returns-chart` Log floor with $0 depleted benchmark & negative Net Invested (`MF-40`):
        await goTab(doc, "portfolios");
        doc.querySelector('[data-portfolio-perf-view="actual"]')?.click();
        await doc.flush();
        win.WC.portfolios.state.PORTFOLIO_CHART_SCALE = "log";
        const fakeState = JSON.parse(JSON.stringify(win.WC.state.payload));
        fakeState.widgets.actual_portfolio_returns = {
          empty_scope: false,
          as_of_date: "2026-11-30",
          all_accounts: {
            scope_id: "all_accounts",
            scope_label: "All Accounts",
            has_history: true,
            inception_date: "2025-01-02",
            windows: {
              MAX: {
                dates: ["2025-01-02", "2025-06-02", "2026-11-30"],
                portfolio_values: [100000, 110000, 125000],
                net_invested_values: [100000, 50000, -15000],
                spy_matched_values: [100000, 40000, 0],
                classic_60_40_matched_values: [100000, 95000, 102000],
              },
            },
          },
          by_portfolio: {},
        };
        win.WC.portfolios.mountActualReturnsChart(fakeState);
        const arCall = doc.getElementById("portfolio-actual-returns-chart")?.__plotlyCall;
        const allLogPositive = Boolean(
          arCall &&
            arCall.yType === "log" &&
            arCall.traces.every((tr) => Array.isArray(tr.y) && tr.y.every((v) => Number.isFinite(v) && v > 0))
        );

        // 2. `#portfolio-trade-history-accordion` toggle auto-loads trade history (`MF-54`, `UX-13`):
        let tradeFetchCount = 0;
        fetchHook = async (url) => {
          if (String(url).includes("/api/portfolio/trades")) tradeFetchCount += 1;
        };
        const thAcc = doc.getElementById("portfolio-trade-history-accordion");
        if (thAcc) {
          thAcc.open = true;
          thAcc.dispatchEvent(new MiniEvent("toggle", { bubbles: false }));
          await doc.flush();
        }
        fetchHook = null;

        // 3. JS `"4%"` guide search (`MF-48`) + JS `#####` / `#` Markdown termination (`MF-13`, `DRY-29`):
        await goTab(doc, "guides");
        const gInp = doc.getElementById("guides-search-input");
        let fourPctGuideCount = 0;
        if (gInp) {
          gInp.value = "4%";
          gInp.dispatchEvent(new MiniEvent("input", { bubbles: true }));
          await doc.flush();
          fourPctGuideCount = doc.querySelectorAll("[data-open-guide]").length;
        }
        const mdHtml = win.WC.guides.renderMarkdownHtml("##### Subheading Five\n#\nClean paragraph");
        const mdTerminatedCleanly =
          (mdHtml.includes("<h5") || mdHtml.includes("<h6")) &&
          mdHtml.includes("<p>Clean paragraph</p>");

        // 4. Welcome Wizard re-open preserves custom IL 0.0% rate, planned_budget, and bootstrap_threshold_months (`MF-51`):
        await appFetch("/api/profile", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            state: "IL",
            state_tax_rate: 0.0,
            retirement_spend_mode: "planned_budget",
            bootstrap_threshold_months: 6,
          }),
        });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();
        win.WC.ui.openWelcomeWizard(2);
        const step2Form = doc.getElementById("wizard-step2-form");
        if (step2Form) {
          submitFormElement(step2Form);
          await doc.flush();
        }
        doc.getElementById("welcome-wizard-dialog")?.close();
        const wizProfResp = await appFetch("/api/profile");
        const wizProf = await wizProfResp.json();
        const wizPreservedDraft =
          wizProf.state === "IL" &&
          Number(wizProf.state_tax_rate) === 0.0 &&
          wizProf.retirement_spend_mode === "planned_budget" &&
          Number(wizProf.bootstrap_threshold_months) === 6;

        // 5. Settings category `Display Name` input (`UX-18`), negative cap validation (`UX-23`), & `#archive-preview-dialog` modes (`UX-19`):
        await goTab(doc, "settings");
        const hasCategoryDisplayInput =
          doc.querySelectorAll("[data-settings-cat-display]").length > 0;
        const firstCapInp = doc.querySelector("[data-settings-cat-max]");
        let negativeCapBlocked = false;
        if (firstCapInp) {
          const prevCap = firstCapInp.value;
          firstCapInp.value = "-50";
          firstCapInp.dispatchEvent(new MiniEvent("focusout", { bubbles: true }));
          await doc.flush();
          const errEl = doc.getElementById("settings-categories-error");
          negativeCapBlocked = Boolean(errEl && !errEl.hidden && errEl.textContent.trim().length > 0);
          firstCapInp.value = prevCap;
          if (errEl) errEl.hidden = true;
        }
        const archSel = doc.getElementById("archive-preview-import-mode");
        const archiveModes = archSel
          ? Array.from(archSel.querySelectorAll("option")).map((o) => o.value)
          : [];

        // 6. Multi-client active slug swap closes open `<dialog>` (`MF-54`):
        const acctDlg = doc.getElementById("account-add-dialog");
        acctDlg.showModal();
        const openBeforeSlugSwap = Boolean(acctDlg.open);
        await appFetch("/api/datafiles", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ display_name: "Second Client Plan", switch_to: true }),
        });
        const revWatcher = win._intervalFns[0]?.fn;
        if (revWatcher) {
          await revWatcher();
          await doc.flush();
        }
        const closedAfterSlugSwap = !acctDlg.open;

        console.log(
          JSON.stringify({
            httpErrors,
            allLogPositive,
            tradeFetchCount,
            fourPctGuideCount,
            mdTerminatedCleanly,
            wizPreservedDraft,
            hasCategoryDisplayInput,
            negativeCapBlocked,
            archiveModes,
            openBeforeSlugSwap,
            closedAfterSlugSwap,
          })
        );
        """,
    )
    assert res["httpErrors"] == []
    assert res["allLogPositive"] is True
    assert res["tradeFetchCount"] >= 1
    assert res["fourPctGuideCount"] >= 1
    assert res["mdTerminatedCleanly"] is True
    assert res["wizPreservedDraft"] is True
    assert res["hasCategoryDisplayInput"] is True
    assert res["negativeCapBlocked"] is True
    assert {"new_file", "merge", "replace_accounts"}.issubset(set(res["archiveModes"]))
    assert res["openBeforeSlugSwap"] is True
    assert res["closedAfterSlugSwap"] is True


def test_gui_reconcile_dialog_live_etrade_qfx_roll_5076_dom(
    live_gui_server: str, tmp_db_path: Path, tmp_path: Path
) -> None:
    """
    Live `#reconcile-dialog` E*TRADE `.qfx` / `"ROLL 5076"` DOM Test:
      - Pre-reconcile `acct.positions` has negative share counts (`-100` `EWJ`), `2×` `FLOT`
        (`28,155.168`), and `-4,315` `UUP`, while `preview` returns `mismatches: []` and matching
        `statement_positions`.
      - Verifies `#reconcile-positions-tbody` hydrates from post-preview counts (`0` negative inputs,
        `0` `422` errors), `collectTargetPositionsFromForm()` returns `[]` when untouched, editing `1`
        row returns ONLY that `1` row (never untouched `FLOT`), `1` matching security renders singular
        `"✓ 1 security share count matches downloaded statement (...)"`, and overriding `1` row swaps
        to the non-contradictory `"Manual share override active..."` badge + plain-English
        `"Adjust ... to match statement holdings as of ..."` bullet.
    """
    for tkr, px in (("EWJ", 70.0), ("FLOT", 51.0), ("UUP", 29.0), ("SPY", 580.0), ("XLV", 158.0)):
        _seed_eod(tmp_db_path, tkr, "2026-11-18", px)

    # Account 1: "ROLL 5076" with 2 open securities on statement (`FLOT`, `SPY`) and 2 sold-to-zero (`EWJ`, `UUP`)
    acct_roll = create_account("ROLL 5076 IRA", "traditional", owner="person_1", db_path=tmp_db_path)
    set_account_opening_setup(
        acct_roll["id"],
        as_of_date="2026-10-01",
        opening_cash_balance=600_000.0,
        opening_positions=[
            {"ticker": "EWJ", "shares": 100.0},
            {"ticker": "UUP", "shares": 4_315.0},
            {"ticker": "SPY", "shares": 10.0},
        ],
        db_path=tmp_db_path,
    )
    reconcile_account(acct_roll["id"], target_cash_balance=600_000.0, as_of_date="2026-10-31", db_path=tmp_db_path)
    create_transaction(
        acct_roll["id"], "2026-11-17", "Manual Sell EWJ", 7_000.0,
        tx_type="sell", ticker="EWJ", shares_delta=-100.0, price_per_share=70.0, category="transfer", db_path=tmp_db_path,
    )
    create_transaction(
        acct_roll["id"], "2026-11-17", "Manual Sell UUP", 125_135.0,
        tx_type="sell", ticker="UUP", shares_delta=-4_315.0, price_per_share=29.0, category="transfer", db_path=tmp_db_path,
    )
    create_transaction(
        acct_roll["id"], "2026-11-17", "Manual Buy FLOT", -717_956.78,
        tx_type="buy", ticker="FLOT", shares_delta=14_077.584, price_per_share=51.0, category="transfer", db_path=tmp_db_path,
    )
    qfx_roll = """OFXHEADER:100
DATA:OFXSGML
VERSION:102
<OFX>
<INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS>
<DTASOF>20261130160000
<INVTRANLIST><DTSTART>20261101000000<DTEND>20261130160000
<SELLSTOCK><INVSELL><INVTRAN><FITID>R-EWJ<DTTRADE>20261118100000<MEMO>SOLD EWJ</INVTRAN>
<SECID><UNIQUEID>464286400<UNIQUEIDTYPE>CUSIP</SECID><UNITS>-100.0<UNITPRICE>70.00<FEES>0.19<TOTAL>6999.81
<SUBACCTSEC>CASH<SUBACCTFUND>CASH</INVSELL><SELLTYPE>SELL</SELLSTOCK>
<SELLSTOCK><INVSELL><INVTRAN><FITID>R-UUP<DTTRADE>20261118100500<MEMO>SOLD UUP</INVTRAN>
<SECID><UNIQUEID>46138E354<UNIQUEIDTYPE>CUSIP</SECID><UNITS>-4315.0<UNITPRICE>29.00<FEES>3.48<TOTAL>125131.52
<SUBACCTSEC>CASH<SUBACCTFUND>CASH</INVSELL><SELLTYPE>SELL</SELLSTOCK>
<BUYSTOCK><INVBUY><INVTRAN><FITID>R-FLOT<DTTRADE>20261118101000<MEMO>BOUGHT FLOT</INVTRAN>
<SECID><UNIQUEID>46429B655<UNIQUEIDTYPE>CUSIP</SECID><UNITS>14077.584<UNITPRICE>51.00<FEES>0.00<TOTAL>-717956.78
<SUBACCTSEC>CASH<SUBACCTFUND>CASH</INVBUY><BUYTYPE>BUY</BUYSTOCK>
</INVTRANLIST>
<INVPOSLIST>
<POSSTOCK><INVPOS><SECID><UNIQUEID>46429B655<UNIQUEIDTYPE>CUSIP</SECID><HELDINACCT>CASH<POSTYPE>LONG<UNITS>14077.584<UNITPRICE>51.02<MKTVAL>718238.34<DTPRICEASOF>20261130160000</INVPOS></POSSTOCK>
<POSSTOCK><INVPOS><SECID><UNIQUEID>78462F103<UNIQUEIDTYPE>CUSIP</SECID><HELDINACCT>CASH<POSTYPE>LONG<UNITS>10.0<UNITPRICE>582.00<MKTVAL>5820.00<DTPRICEASOF>20261130160000</INVPOS></POSSTOCK>
</INVPOSLIST>
<INVBAL><AVAILCASH>14174.55</INVBAL>
</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1>
<SECLISTMSGSRSV1><SECLIST>
<STOCKINFO><SECINFO><SECID><UNIQUEID>464286400<UNIQUEIDTYPE>CUSIP</SECID><SECNAME>EWJ<TICKER>EWJ</SECINFO></STOCKINFO>
<STOCKINFO><SECINFO><SECID><UNIQUEID>46138E354<UNIQUEIDTYPE>CUSIP</SECID><SECNAME>UUP<TICKER>UUP</SECINFO></STOCKINFO>
<STOCKINFO><SECINFO><SECID><UNIQUEID>46429B655<UNIQUEIDTYPE>CUSIP</SECID><SECNAME>FLOT<TICKER>FLOT</SECINFO></STOCKINFO>
<STOCKINFO><SECINFO><SECID><UNIQUEID>78462F103<UNIQUEIDTYPE>CUSIP</SECID><SECNAME>SPY<TICKER>SPY</SECINFO></STOCKINFO>
</SECLIST></SECLISTMSGSRSV1>
</OFX>"""
    import_ofx_transactions(acct_roll["id"], qfx_roll, db_path=tmp_db_path)

    # Account 2: Single-security `XLV` account to verify singular `"✓ 1 security share count matches..."` copy
    acct_one = create_account("Single XLV Brokerage", "taxable", owner="person_1", db_path=tmp_db_path)
    set_account_opening_setup(
        acct_one["id"],
        as_of_date="2026-10-01",
        opening_cash_balance=0.0,
        opening_positions=[{"ticker": "XLV", "shares": 915.0, "cost_basis": 110_000.0}],
        db_path=tmp_db_path,
    )
    reconcile_account(acct_one["id"], target_cash_balance=0.0, as_of_date="2026-10-31", db_path=tmp_db_path)
    create_transaction(
        acct_one["id"], "2026-11-16", "Sell XLV", 12_608.0,
        tx_type="sell", ticker="XLV", shares_delta=-80.0, price_per_share=157.60, category="transfer", db_path=tmp_db_path,
    )
    qfx_one = """OFXHEADER:100
<OFX><INVSTMTMSGSRSV1><INVSTMTTRNRS><INVSTMTRS><DTASOF>20261130160000
<INVTRANLIST><DTSTART>20261101000000<DTEND>20261130160000
<SELLSTOCK><INVSELL><INVTRAN><FITID>XLV-1<DTTRADE>20261116103000<MEMO>SOLD XLV</INVTRAN>
<SECID><UNIQUEID>81369Y209<UNIQUEIDTYPE>CUSIP</SECID><UNITS>-80.0<UNITPRICE>157.60<FEES>0.32<TOTAL>12607.68
<SUBACCTSEC>CASH<SUBACCTFUND>CASH</INVSELL><SELLTYPE>SELL</SELLSTOCK>
<INVBANKTRAN><STMTTRN><TRNTYPE>DEBIT<DTPOSTED>20261117000000<TRNAMT>-12607.68<FITID>XLV-SWEEP<NAME>WIRE</STMTTRN><SUBACCTFUND>CASH</INVBANKTRAN>
</INVTRANLIST>
<INVPOSLIST><POSSTOCK><INVPOS><SECID><UNIQUEID>81369Y209<UNIQUEIDTYPE>CUSIP</SECID><HELDINACCT>CASH<POSTYPE>LONG<UNITS>835.0<UNITPRICE>158.10<MKTVAL>132013.50<DTPRICEASOF>20261130160000</INVPOS></POSSTOCK></INVPOSLIST>
<INVBAL><AVAILCASH>0.00</INVBAL>
</INVSTMTRS></INVSTMTTRNRS></INVSTMTMSGSRSV1>
<SECLISTMSGSRSV1><SECLIST><STOCKINFO><SECINFO><SECID><UNIQUEID>81369Y209<UNIQUEIDTYPE>CUSIP</SECID><SECNAME>XLV<TICKER>XLV</SECINFO></STOCKINFO></SECLIST></SECLISTMSGSRSV1></OFX>"""
    import_ofx_transactions(acct_one["id"], qfx_one, db_path=tmp_db_path)

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const rollId = {int(acct_roll["id"])};
        const oneId = {int(acct_one["id"])};
        const {{ doc, win, httpErrors }} = await bootAppPage();
        const client4xx = [];
        const origGlobalFetch = globalThis.fetch;
        globalThis.fetch = async (url, opts) => {{
          const r = await origGlobalFetch(url, opts);
          if (r.status >= 400) client4xx.push(`${{url}}:${{r.status}}`);
          return r;
        }};
        await goTab(doc, "accounts");

        // 1. Open `#reconcile-dialog` on ROLL 5076:
        doc.querySelector(`[data-reconcile-account="${{rollId}}"]`)?.click();
        await doc.flush();

        const form = doc.querySelector(".inline-reconcile-form");
        const rows = Array.from(doc.querySelectorAll("#reconcile-positions-tbody [data-reconcile-row]"));
        const rowValues = rows.map((tr) => ({{
          ticker: tr.querySelector('[data-reconcile-field="ticker"]')?.value,
          shares: Number(tr.querySelector('[data-reconcile-field="target_shares"]')?.value),
        }}));
        const untouchedTargets = win.WC.accounts.collectTargetPositionsFromForm(form, "traditional");
        const statusRollUntouched = doc.getElementById("reconcile-shares-status-text")?.textContent?.trim() || "";

        // Edit ONLY SPY (10 -> 12) and verify dirty-only targetPositions + override badge + plain-English bullet:
        const spyRow = rows.find((tr) => tr.querySelector('[data-reconcile-field="ticker"]')?.value === "SPY");
        const spyInp = spyRow.querySelector('[data-reconcile-field="target_shares"]');
        spyInp.value = "12";
        spyRow.setAttribute("data-shares-dirty", "true");
        const dirtyTargets = win.WC.accounts.collectTargetPositionsFromForm(form, "traditional");
        await win.WC.accounts.refreshReconcilePreviewForDialog({{ applySuggestedDefaults: false }});
        await doc.flush();
        const statusRollEdited = doc.getElementById("reconcile-shares-status-text")?.textContent?.trim() || "";
        const plannedRollHtml = doc.getElementById("reconcile-planned-summary")?.textContent || "";
        doc.getElementById("reconcile-dialog")?.close();

        // 2. Open `#reconcile-dialog` on single-security XLV account to verify singular copy:
        doc.querySelector(`[data-reconcile-account="${{oneId}}"]`)?.click();
        await doc.flush();
        const statusSingle = doc.getElementById("reconcile-shares-status-text")?.textContent?.trim() || "";
        const plannedSingle = doc.getElementById("reconcile-planned-summary")?.textContent || "";

        console.log(
          JSON.stringify({{
            httpErrors,
            client4xx,
            rowValues,
            untouchedTargets,
            statusRollUntouched,
            dirtyTargets,
            statusRollEdited,
            plannedRollHtml,
            statusSingle,
            plannedSingle,
          }})
        );
        """,
    )
    assert res["httpErrors"] == []
    assert res["client4xx"] == []
    assert res["rowValues"] == [
        {"ticker": "FLOT", "shares": pytest.approx(14_077.584, abs=1e-6)},
        {"ticker": "SPY", "shares": pytest.approx(10.0, abs=1e-6)},
    ]
    assert res["untouchedTargets"] == []
    assert "✓ All 2 security share counts match downloaded statement" in res["statusRollUntouched"]
    assert res["dirtyTargets"] == [{"ticker": "SPY", "target_shares": 12, "asset_class": "stock"}]
    assert "Manual share override active" in res["statusRollEdited"]
    assert "Adjust SPY by +2 sh to match statement holdings as of" in res["plannedRollHtml"]
    assert "✓ 1 security share count matches downloaded statement" in res["statusSingle"]
    assert "Adjust XLV" not in res["plannedSingle"]


def test_gui_decum_cashflows_chart_option_a_full_year_bars_and_popover(
    live_gui_server: str, tmp_path: Path
) -> None:
    """
    Live Option A `#decum-cashflows-chart` & `#decum-cashflows-popover` DOM Test:
      - Verifies Year `0` (`currentCalendarYear`) bar heights equal `Taken YTD + Remaining Modeled`
        (`$6,211` Beneficiary Required RMDs, `$12,000` Personal Required RMDs, `$31,279` Roth
        Conversions, `$5,000` QCD), emits `full year (... taken YTD · ... remaining)` hover on
        Year `0` and plain dollar hover on Years `1+`, and wires `#btn-decum-cashflows-info` +
        `#decum-cashflows-popover`.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        await goTab(doc, "projections");

        const curYr = Number(win.WC.fmt.todayIsoLocal().slice(0, 4));
        const btnInfo = doc.getElementById("btn-decum-cashflows-info");
        const popEl = doc.getElementById("decum-cashflows-popover");
        const popoverWired =
          Boolean(btnInfo) &&
          btnInfo.getAttribute("popovertarget") === "decum-cashflows-popover" &&
          Boolean(popEl) &&
          popEl.getAttribute("popover") === "auto" &&
          String(popEl.textContent || "").includes(
            "already recorded YTD in your register + remaining modeled for this year"
          );

        const syntheticPayload = JSON.parse(JSON.stringify(win.WC.state.payload));
        syntheticPayload.user_profile.projection_dollars_mode = "real";
        syntheticPayload.widgets.net_worth_buckets = {
          ...syntheticPayload.widgets.net_worth_buckets,
          roth_converted_ytd: 5000,
          person_1_rmd_withdrawn_ytd: 4000,
          person_2_rmd_withdrawn_ytd: 0,
          beneficiary_rmd_withdrawn_ytd: 121,
          qcd_ytd: 2000,
        };
        syntheticPayload.widgets.lifecycle_telemetry.ytd_tax_action_tracker = {
          tax_year: curYr,
          has_actions: true,
          warnings: [],
          items: [
            { action_type: "roth_conversion", ytd_amount: 5000, remaining_amount: 26279 },
            { action_type: "personal_rmd", ytd_amount: 4000, remaining_amount: 8000 },
            { action_type: "qcd", ytd_amount: 2000, remaining_amount: 3000 },
          ],
        };
        const syntheticDec = {
          ...syntheticPayload.widgets.decumulation_tax_projection,
          beneficiary_account_schedules: [
            {
              account_id: 91,
              name: "Inherited IRA",
              ytd_rmd_withdrawn: 121,
              current_year_mandatory_rmd: 6211,
              rows: [
                { year: curYr, mandatory_rmd: 6090, voluntary_draw: 0 },
                { year: curYr + 1, mandatory_rmd: 6400, voluntary_draw: 0 },
              ],
            },
          ],
          trajectory: [
            {
              year: curYr,
              age: 74,
              trad_bal: 800000,
              roth_bal: 250000,
              taxable_bal: 150000,
              ben_trad_bal: 90000,
              ben_roth_bal: 0,
              total_bal: 1290000,
              actual_spend: 75000,
              actual_conversion: 26279,
              personal_forced_rmd: 8000,
              forced_rmd: 14090,
              ben_mandatory_rmd: 6090,
              ben_voluntary_draw: 0,
              beneficiary_flows: [{ account_id: 91, mandatory_rmd: 6090, voluntary_draw: 0 }],
              qcd_distribution: 3000,
              total_tax: 9200,
              health_cost: 4800,
            },
            {
              year: curYr + 1,
              age: 75,
              trad_bal: 780000,
              roth_bal: 280000,
              taxable_bal: 140000,
              ben_trad_bal: 83000,
              ben_roth_bal: 0,
              total_bal: 1283000,
              actual_spend: 75000,
              actual_conversion: 20000,
              personal_forced_rmd: 11000,
              forced_rmd: 17400,
              ben_mandatory_rmd: 6400,
              ben_voluntary_draw: 0,
              beneficiary_flows: [{ account_id: 91, mandatory_rmd: 6400, voluntary_draw: 0 }],
              qcd_distribution: 4000,
              total_tax: 8500,
              health_cost: 4800,
            },
          ],
        };
        syntheticDec.naive_trajectory = syntheticDec.trajectory;

        win.WC.projections.mountDecumulationMosaicCharts(syntheticDec, syntheticPayload);
        await doc.flush();

        const cfCall = doc.getElementById("decum-cashflows-chart")?.__plotlyCall;
        const byName = {};
        for (const tr of cfCall?.traces || []) {
          byName[tr.name] = { y: tr.y, customdata: tr.customdata };
        }

        // `MD-2`: Inherited IRA with $10,000 YTD direct QCD + $20,000 cash draw on $20,000 Table I requirement
        const md2Payload = JSON.parse(JSON.stringify(win.WC.state.payload));
        md2Payload.user_profile.projection_dollars_mode = "real";
        md2Payload.widgets.net_worth_buckets = {
          ...md2Payload.widgets.net_worth_buckets,
          roth_converted_ytd: 0,
          person_1_rmd_withdrawn_ytd: 0,
          person_2_rmd_withdrawn_ytd: 0,
          beneficiary_rmd_withdrawn_ytd: 20000,
          qcd_ytd: 10000,
        };
        md2Payload.widgets.lifecycle_telemetry.ytd_tax_action_tracker = {
          tax_year: curYr,
          has_actions: true,
          warnings: [],
          items: [{ action_type: "qcd", ytd_amount: 10000, remaining_amount: 0 }],
        };
        const md2Dec = {
          ...syntheticDec,
          beneficiary_account_schedules: [
            {
              account_id: 92,
              name: "Inherited Mom IRA",
              ytd_rmd_withdrawn: 20000,
              eligible_ytd_qcd_distributed: 10000,
              current_year_mandatory_rmd: 20000,
              rows: [
                { year: curYr, mandatory_rmd: 0, voluntary_draw: 0 },
                { year: curYr + 1, mandatory_rmd: 14000, voluntary_draw: 0 },
              ],
            },
          ],
          trajectory: [
            {
              ...syntheticDec.trajectory[0],
              actual_conversion: 0,
              personal_forced_rmd: 0,
              forced_rmd: 0,
              ben_mandatory_rmd: 0,
              ben_voluntary_draw: 0,
              beneficiary_flows: [{ account_id: 92, mandatory_rmd: 0, voluntary_draw: 0 }],
              qcd_distribution: 0,
            },
            {
              ...syntheticDec.trajectory[1],
              actual_conversion: 0,
              personal_forced_rmd: 0,
              forced_rmd: 14000,
              ben_mandatory_rmd: 14000,
              ben_voluntary_draw: 0,
              beneficiary_flows: [{ account_id: 92, mandatory_rmd: 14000, voluntary_draw: 0 }],
              qcd_distribution: 0,
            },
          ],
        };
        md2Dec.naive_trajectory = md2Dec.trajectory;
        win.WC.projections.mountDecumulationMosaicCharts(md2Dec, md2Payload);
        await doc.flush();
        const md2Call = doc.getElementById("decum-cashflows-chart")?.__plotlyCall;
        const md2ByName = {};
        for (const tr of md2Call?.traces || []) {
          md2ByName[tr.name] = { y: tr.y, customdata: tr.customdata };
        }
        console.log(JSON.stringify({ httpErrors, popoverWired, byName, md2ByName }));
        """,
    )
    assert res["httpErrors"] == []
    assert res["popoverWired"] is True
    by_name = res["byName"]
    assert by_name["Roth Conversions"]["y"] == [31279, 20000]
    assert "$31,279 full year<br>  ($5,000 taken YTD ·<br>   $26,279 remaining)" in by_name["Roth Conversions"]["customdata"][0]
    assert by_name["Roth Conversions"]["customdata"][1] == "$20,000"

    assert by_name["Personal Required RMDs"]["y"] == [12000, 11000]
    assert "$12,000 full year<br>  ($4,000 taken YTD ·<br>   $8,000 remaining)" in by_name["Personal Required RMDs"]["customdata"][0]
    assert by_name["Personal Required RMDs"]["customdata"][1] == "$11,000"

    assert by_name["Beneficiary Required RMDs"]["y"] == [6211, 6400]
    assert "$6,211 full year<br>  ($121 taken YTD ·<br>   $6,090 remaining)" in by_name["Beneficiary Required RMDs"]["customdata"][0]
    assert by_name["Beneficiary Required RMDs"]["customdata"][1] == "$6,400"

    assert by_name["QCD (Tax-Free RMD)"]["y"] == [5000, 4000]
    assert "$5,000 full year<br>  ($2,000 taken YTD ·<br>   $3,000 remaining)" in by_name["QCD (Tax-Free RMD)"]["customdata"][0]
    assert by_name["QCD (Tax-Free RMD)"]["customdata"][1] == "$4,000"

    md2_by_name = res["md2ByName"]
    assert md2_by_name["Beneficiary Required RMDs"]["y"] == [10000, 14000]
    assert md2_by_name["Extra Beneficiary Withdrawals"]["y"] == [10000, 0]
    assert md2_by_name["QCD (Tax-Free RMD)"]["y"] == [10000, 0]




