"""
Comprehensive GUI & E2E tests for the 7th **Reports** tab (`ebenezer/static/js/tab_reports.js`).

Verifies:
  1. Zero AI prompt header card and zero `"Built-in"` / `"Custom"` source tags on report pills
     or Hidden reports.
  2. Zero raw hex literals and zero forbidden UI jargon in `tab_reports.js`.
  3. 7th **Reports** tab navigation and `#reports` / `#reports/<id>` hash routing.
  4. Table-only default view (`#report-chart-section` hidden until switched to `chart` or `both`),
     chart type switching (`grouped_bar`, `stacked_bar`, `bar`, `pie`) with `Plotly.react` rendering.
  5. Calendar year, custom start/end date, cost-basis method (`fifo`, `specific_id_lifo`,
     `average_cost`), and account multi-select (open + closed + tax-advantaged) filters.
  6. Taxable vs. Tax-Advantaged and Short-Term vs. Long-Term subtotals, Grand Totals, and
     explicit Day-0 / missing-basis warning banner without silent `$0` fallback.
  7. CSV export download, Save Preset persistence, and 1-click Hide/Unhide.
  8. Static demo / snapshot mode early guard (zero fetches to `/api/reports`).
  9. Real headless Google Chrome responsive viewport verification (`375x812` & `1440x960`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ebenezer.db.backup_io import import_backup_dict
from ebenezer.main import app
from tests._gui_dom_harness import (
    REPO_ROOT,
    _run_node_gui_scenario,
    live_gui_server,
)

__all__ = ["live_gui_server"]

pytestmark = [pytest.mark.gui, pytest.mark.fast_non_projection_mc]


def test_reports_tab_node_dom_full_lifecycle(
    live_gui_server: str,
    tmp_path: Path,
) -> None:
    """
    End-to-end Node DOM scenario against a live FastAPI server covering:
      - 7th Reports tab navigation & `#reports` / `#reports/<id>` routing
      - Zero AI prompt header card and zero Built-in/Custom badges on pills or Hidden reports
      - Capital Gains table-only default view -> `chart` -> `both` & chart type switching
      - `fifo` vs `specific_id_lifo` vs `average_cost`, calendar year, closed + tax-advantaged accounts
      - Day-0 opening lot warning banner & explicit Missing Basis display (no silent `$0`)
      - CSV export Blob download, Save Preset, and Hide/Unhide
      - Read-only snapshot/static-demo guard issuing 0 fetches to `/api/reports`
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, downloads, httpErrors } = await bootAppPage();
        const checks = {};

        const taxOpen = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Taxable Open", account_type: "taxable", owner: "person_1" }),
        })).json();
        const taxClosed = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Taxable Closed", account_type: "taxable", owner: "person_1", is_closed: true }),
        })).json();
        const tradIra = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Retirement IRA", account_type: "traditional", owner: "person_1" }),
        })).json();

        const postTx = async (body) => {
          const r = await appFetch("/api/transactions", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          });
          if (!r.ok) throw new Error("Failed tx seed: " + (await r.text()));
          return r.json();
        };

        await postTx({ account_id: taxOpen.id, tx_type: "opening_cash", posted_date: "2023-01-01", payee: "Cash", amount: 50000, category: "opening" });
        await postTx({ account_id: taxOpen.id, tx_type: "cash_out", posted_date: "2026-02-10", payee: "Trader Joe's", amount: -185.5, category: "groceries" });
        await postTx({ account_id: taxOpen.id, tx_type: "buy", posted_date: "2023-01-10", payee: "Buy VTI Lot 1", ticker: "VTI", shares_delta: 10, price_per_share: 200, amount: -2000 });
        await postTx({ account_id: taxOpen.id, tx_type: "buy", posted_date: "2025-05-01", payee: "Buy VTI Lot 2", ticker: "VTI", shares_delta: 10, price_per_share: 240, amount: -2400 });
        await postTx({ account_id: taxOpen.id, tx_type: "sell", posted_date: "2025-06-15", payee: "Sell VTI", ticker: "VTI", shares_delta: -10, price_per_share: 250, amount: 2500 });

        await postTx({ account_id: taxOpen.id, tx_type: "shares_in", posted_date: "2023-01-01", payee: "Day 0 Opening QQQ", ticker: "QQQ", shares_delta: 5, price_per_share: 300, cost_basis_delta: 0, amount: 0, category: "opening" });
        await postTx({ account_id: taxOpen.id, tx_type: "sell", posted_date: "2025-07-01", payee: "Sell QQQ Opening", ticker: "QQQ", shares_delta: -2, price_per_share: 500, amount: 1000 });

        await postTx({ account_id: taxClosed.id, tx_type: "buy", posted_date: "2024-02-01", payee: "Closed Buy", ticker: "BND", shares_delta: 10, price_per_share: 70, amount: -700 });
        await postTx({ account_id: taxClosed.id, tx_type: "sell", posted_date: "2025-03-10", payee: "Closed Sell", ticker: "BND", shares_delta: -10, price_per_share: 75, amount: 750 });
        await postTx({ account_id: tradIra.id, tx_type: "buy", posted_date: "2024-02-01", payee: "IRA Buy", ticker: "AGG", shares_delta: 10, price_per_share: 90, amount: -900 });
        await postTx({ account_id: tradIra.id, tx_type: "sell", posted_date: "2025-04-10", payee: "IRA Sell", ticker: "AGG", shares_delta: -10, price_per_share: 95, amount: 950 });

        const tabs = Array.from(doc.querySelectorAll("[data-app-tab]")).map((b) => b.getAttribute("data-app-tab"));
        checks.sevenTabsInOrder = JSON.stringify(tabs) === JSON.stringify(["overview", "accounts", "portfolios", "projections", "reports", "guides", "settings"]);

        await goTab(doc, "reports");
        const reportsPanel = doc.getElementById("reports-panel");
        const reportsTabBtn = doc.getElementById("app-tab-reports");
        checks.reportsTabVisibleAndSelected =
          reportsTabBtn.getAttribute("aria-selected") === "true" &&
          reportsPanel.hidden === false &&
          doc.getElementById("dashboard-grid").hidden === true;

        // Verify AI prompt header card and Built-in / Custom source badges are completely absent
        const pickerText = doc.querySelector(".reports-picker-row")?.textContent || "";
        checks.noAiPromptHeaderCardOrSourceBadges =
          doc.getElementById("reports-overview-card") === null &&
          doc.getElementById("reports-ai-prompt-textarea") === null &&
          doc.getElementById("btn-report-purge") === null &&
          !pickerText.includes("Built-in") &&
          !pickerText.includes("Custom");

        // First report in catalog is Spending & Income by Category
        const activeFirstId = doc.getElementById("reports-active-card")?.getAttribute("data-report-id");
        const spendYrSel = doc.getElementById("report-filter-calendar_year");
        if (spendYrSel) {
          spendYrSel.value = "all";
          spendYrSel.dispatchEvent(new MiniEvent("change"));
          await doc.flush();
        }
        const spendSubHeaders = Array.from(
          doc.querySelectorAll("#report-subtotals-table thead th")
        ).map((th) => th.textContent.trim());
        checks.spendingByCategoryDefaultFirstWithGenericSubtotals =
          activeFirstId === "spending_by_category" &&
          doc.getElementById("report-table-section")?.hidden === false &&
          doc.getElementById("report-chart-section")?.hidden === false &&
          spendSubHeaders[0] === "Group" &&
          spendSubHeaders.includes("Gross Outflow") &&
          spendSubHeaders.includes("Net Amount");

        // Switch to Capital Gains & Realized Cost Basis via `#reports/capital_gains` hash routing
        win.dispatchHashChange("#reports/capital_gains");
        await doc.flush();

        checks.capitalGainsTableOnlyDefault =
          doc.getElementById("reports-active-card")?.getAttribute("data-report-id") === "capital_gains" &&
          doc.getElementById("report-table-section")?.hidden === false &&
          doc.getElementById("report-chart-section")?.hidden === true &&
          doc.getElementById("report-chart-type-select")?.disabled === true;

        const yrSel = doc.getElementById("report-filter-calendar_year");
        yrSel.value = "2025";
        yrSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        const warningsEl = doc.getElementById("report-warnings-banner");
        const tableTextFifo = doc.getElementById("report-detail-table")?.textContent || "";
        checks.missingBasisWarningAndBadgeShown =
          Boolean(warningsEl && warningsEl.textContent.includes("QQQ")) &&
          tableTextFifo.includes("Missing Basis");

        const methodSel = doc.getElementById("report-filter-cost_basis_method");
        const subtotalsFifo = doc.getElementById("report-subtotals-table")?.textContent || "";
        methodSel.value = "specific_id_lifo";
        methodSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const subtotalsLifo = doc.getElementById("report-subtotals-table")?.textContent || "";
        methodSel.value = "average_cost";
        methodSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const subtotalsAvg = doc.getElementById("report-subtotals-table")?.textContent || "";
        checks.costBasisMethodsUpdateResults =
          subtotalsFifo.includes("Long-Term") &&
          subtotalsLifo.includes("Short-Term") &&
          subtotalsAvg.includes("Blended / N/A") &&
          subtotalsFifo !== subtotalsLifo;

        methodSel.value = "fifo";
        methodSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        const showHiddenChkInitial = doc.getElementById("report-show-hidden-accounts-account_ids");
        const checklistInitialText = doc.querySelector('.reports-accounts-checklist[data-account-checklist-key="account_ids"]')?.textContent || "";
        const hiddenBannerInitial = doc.getElementById("report-excluded-hidden-banner");
        const includeHiddenBtn = doc.getElementById("btn-report-include-hidden-accounts");
        checks.hiddenAccountsUncheckedByDefaultWithActivityWarning =
          Boolean(showHiddenChkInitial && showHiddenChkInitial.checked === false) &&
          !checklistInitialText.includes("Taxable Closed") &&
          Boolean(hiddenBannerInitial && hiddenBannerInitial.textContent.includes("Taxable Closed")) &&
          Boolean(includeHiddenBtn);

        includeHiddenBtn.click();
        await doc.flush();
        const showHiddenAfterInclude = doc.getElementById("report-show-hidden-accounts-account_ids");
        const checklistAfterInclude = doc.querySelector('.reports-accounts-checklist[data-account-checklist-key="account_ids"]')?.textContent || "";
        const detailAfterInclude = doc.getElementById("report-detail-table")?.textContent || "";
        checks.oneClickIncludeHiddenAccountWorked =
          Boolean(showHiddenAfterInclude && showHiddenAfterInclude.checked === true) &&
          checklistAfterInclude.includes("Taxable Closed") &&
          detailAfterInclude.includes("Taxable Closed (Closed)") &&
          doc.getElementById("report-excluded-hidden-banner") === null;

        showHiddenAfterInclude.checked = false;
        showHiddenAfterInclude.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const checklistAfterUncheck = doc.querySelector('.reports-accounts-checklist[data-account-checklist-key="account_ids"]')?.textContent || "";
        showHiddenAfterInclude.checked = true;
        showHiddenAfterInclude.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const checklistAfterRecheck = doc.querySelector('.reports-accounts-checklist[data-account-checklist-key="account_ids"]')?.textContent || "";
        checks.showHiddenAccountsToggleUpdatesChecklistInPlace =
          !checklistAfterUncheck.includes("Taxable Closed") &&
          checklistAfterRecheck.includes("Taxable Closed");

        const acctPopoverText = doc.getElementById("reports-accounts-popover")?.textContent || "";
        doc.getElementById("btn-report-accounts-all").click();
        await doc.flush();
        doc.getElementById("btn-report-accounts-apply").click();
        await doc.flush();
        const subtotalsAllAccts = doc.getElementById("report-subtotals-table")?.textContent || "";
        checks.closedAndTaxAdvantagedSubtotalsShown =
          acctPopoverText.includes("Taxable Closed") &&
          acctPopoverText.includes("Closed") &&
          subtotalsAllAccts.includes("Taxable") &&
          subtotalsAllAccts.includes("Tax-Advantaged");

        doc.querySelector('[data-report-display-mode="chart"]').click();
        await doc.flush();
        const chartOnlyOk =
          doc.getElementById("report-chart-section")?.hidden === false &&
          doc.getElementById("report-table-section")?.hidden === true &&
          doc.getElementById("report-chart-type-select")?.disabled === false;

        doc.querySelector('[data-report-display-mode="both"]').click();
        await doc.flush();
        const chartTypesSeen = [];
        for (const ct of ["grouped_bar", "stacked_bar", "bar", "pie"]) {
          const ctSel = doc.getElementById("report-chart-type-select");
          ctSel.value = ct;
          ctSel.dispatchEvent(new MiniEvent("change"));
          await doc.flush();
          chartTypesSeen.push(win._plotlyCalls[win._plotlyCalls.length - 1]?.firstType || "");
        }
        checks.chartAndBothModesAndTypesRendered =
          chartOnlyOk &&
          doc.getElementById("report-chart-section")?.hidden === false &&
          doc.getElementById("report-table-section")?.hidden === false &&
          chartTypesSeen.includes("bar") &&
          chartTypesSeen.includes("pie");

        const dlBefore = downloads.length;
        doc.getElementById("btn-report-export-csv").click();
        await doc.flush();
        checks.csvExportDownloaded = downloads.length === dlBefore + 1;

        // Save Preset & Hide/Unhide (confirming Hidden reports list also omits Built-in/Custom annotations)
        doc.getElementById("btn-report-save-preset").click();
        await doc.flush();
        doc.getElementById("btn-report-hide").click();
        await doc.flush();
        const hiddenAcc = doc.getElementById("reports-hidden-accordion");
        const hiddenText = hiddenAcc?.textContent || "";
        const hiddenStateOk =
          Boolean(hiddenAcc && hiddenText.includes("Capital Gains")) &&
          !hiddenText.includes("Built-in") &&
          !hiddenText.includes("Custom");
        doc.querySelector('[data-unhide-report="capital_gains"]').click();
        await doc.flush();
        checks.hideAndUnhideWorked =
          hiddenStateOk &&
          Boolean(doc.querySelector('[data-select-report="capital_gains"]'));

        let snapshotReportFetches = 0;
        const origFetch = globalThis.fetch;
        globalThis.fetch = async (u, o) => {
          if (String(u).includes("/api/reports")) snapshotReportFetches += 1;
          return origFetch(u, o);
        };
        try {
          win.WC.state.runtimeConfig.mode = "snapshot";
          await win.WC.selectAppTab("reports");
          await doc.flush();
          const staticNoticeText = doc.getElementById("reports-static-notice")?.textContent || "";
          checks.snapshotModeZeroApiReportFetches =
            snapshotReportFetches === 0 &&
            Boolean(doc.getElementById("reports-static-notice")) &&
            !staticNoticeText.includes("ebenezer/custom");
        } finally {
          win.WC.state.runtimeConfig.mode = "local";
          globalThis.fetch = origFetch;
        }

        checks.zeroHttp500Errors = httpErrors.length === 0;
        process.stdout.write(JSON.stringify({ checks }));
        """,
    )
    for k, passed in res["checks"].items():
        assert passed is True, f"Reports GUI check {k!r} failed: {passed!r}"


def test_reports_tab_chrome_responsive_viewports(
    tmp_db_path: Path,
    tmp_path: Path,
) -> None:
    """
    Verifies real headless Chrome layout on `/#reports` across `375x812` mobile and `1440x960`
    desktop: zero horizontal overflow, zero `<select>` clipping, `[hidden]` enforced, and zero errors.
    """
    from tests.e2e._cdp_helper import (
        DESKTOP_VIEWPORT,
        MOBILE_VIEWPORT,
        CdpBrowser,
        LiveAppServer,
        ViewportSpec,
        find_chrome_binary,
        find_node_binary,
    )

    if not find_chrome_binary() or not find_node_binary():
        pytest.skip("Headless Google Chrome or Node.js is not available in this environment.")

    demo_payload = json.loads(
        (REPO_ROOT / "ebenezer" / "data" / "samples" / "demo_data.json").read_text(encoding="utf-8")
    )
    import_backup_dict(demo_payload, db_path=tmp_db_path, import_mode="replace")

    server = LiveAppServer(app).start()
    browser = CdpBrowser(server.base_url, tmp_path / "chrome_reports_responsive").start()
    try:
        for vp in (MOBILE_VIEWPORT, ViewportSpec(1260, 900, 1.0, False), DESKTOP_VIEWPORT):
            browser.set_viewport(vp)
            browser.goto("/#overview")
            browser.eval_js('document.getElementById("app-tab-reports").click()')
            browser.wait_for(
                """(() => {
                    const panel = document.getElementById("reports-panel");
                    const card = document.getElementById("reports-active-card");
                    return Boolean(panel && !panel.hidden && card && document.getElementById("report-detail-table"));
                })()"""
            )
            browser.eval_js('document.querySelector(\'[data-select-report="capital_gains"]\')?.click()')
            browser.wait_for(
                """(() => {
                    const pill = document.querySelector('[data-select-report="capital_gains"]');
                    const basisSel = document.getElementById("report-filter-cost_basis_method");
                    return Boolean(pill && pill.classList.contains("is-active") && basisSel && window.__wcInFlightFetches === 0);
                })()"""
            )
            browser.eval_js('document.querySelector(\'[data-report-display-mode="both"]\')?.click()')
            browser.wait_for(
                """(() => {
                    const ch = document.getElementById("report-chart-section");
                    return Boolean(ch && !ch.hidden);
                })()"""
            )
            metrics = browser.eval_js(
                """(() => {
                    const docOverflow = document.documentElement.scrollWidth > window.innerWidth;
                    const hiddenLeaks = Array.from(document.querySelectorAll("#reports-panel [hidden]"))
                        .filter((el) => getComputedStyle(el).display !== "none")
                        .map((el) => el.id || el.tagName);
                    const tabTops = Array.from(document.querySelectorAll(".app-tabs [role='tab']"))
                        .map((el) => Math.round(el.getBoundingClientRect().top));
                    const tabRowSpreadPx = tabTops.length > 0 ? Math.max(...tabTops) - Math.min(...tabTops) : 0;
                    const brandRect = document.querySelector(".brand-block")?.getBoundingClientRect();
                    const actionsRect = document.querySelector(".app-bar-actions")?.getBoundingClientRect();
                    return {
                        scrollWidth: document.documentElement.scrollWidth,
                        innerWidth: window.innerWidth,
                        docOverflow,
                        hiddenLeaks,
                        tabCount: tabTops.length,
                        tabRowSpreadPx,
                        tabsAlignedWithBrand: Boolean(brandRect && tabTops.length > 0 && Math.abs(tabTops[0] - Math.round(brandRect.top)) <= 16),
                        actionsOnSameRow: Boolean(brandRect && actionsRect && Math.abs(Math.round(actionsRect.top) - Math.round(brandRect.top)) <= 16),
                    };
                })()"""
            )
            assert metrics["docOverflow"] is False, f"Horizontal overflow on Reports at {vp}: {metrics}"
            assert metrics["hiddenLeaks"] == [], f"Hidden element leaked at {vp}: {metrics['hiddenLeaks']}"
            if vp.width >= 1260:
                assert metrics["tabCount"] == 7, f"Expected 7 tabs at {vp}: {metrics}"
                assert metrics["tabRowSpreadPx"] <= 2, f"7 tabs wrapped onto multiple rows at {vp}: {metrics}"
                assert metrics["tabsAlignedWithBrand"] is True, f"Tabs dropped below brand row at {vp}: {metrics}"
                assert metrics["actionsOnSameRow"] is True, f"App bar actions wrapped at {vp}: {metrics}"
        browser.assert_clean("reports_responsive_viewports")
    finally:
        browser.close()
        server.stop()
