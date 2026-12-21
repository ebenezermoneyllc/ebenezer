"""
GUI Tests for Portfolios Tab (Strategy Builder, Sleeves, Multi-Portfolio Comparison,
Actual Returns, Wash-Sale Flags, Intraday Sparklines & Price Freshness Badges).
"""

from pathlib import Path
from typing import Tuple

import pytest

from tests._gui_dom_harness import (
    _run_node_gui_scenario,
    live_gui_server,
)

__all__ = ["live_gui_server"]

pytestmark = pytest.mark.gui


def test_portfolio_strategy_builder_presets_saved_strategies_and_sleeves(
    live_gui_server: str, tmp_path: Path
):
    """
    Exercises interactive controls on `Portfolios`:
    `#portfolio` -> `#portfolios` redirect, Market & Holdings Today strip (1-day session SVG sparklines for
    `DIA, SPY, QQQ, ^IRX, ^TNX`), `Today's Trade Highlights` + popover, Multi-Portfolio CRUD + side-by-side
    comparison (`#portfolio-manage-dialog`, `#portfolio-active-select`, `[data-select-portfolio-id]`),
    synchronized 3-panel Plotly chart (`1Y | 3Y | 5Y | 10Y | Max`, `Log | Linear`, `Reset Zoom`, debounced
    `plotly_relayout` zoom calling `/api/portfolio/backtest`), `Current Investment Positions` with Today's ±,
    and collapsible `#portfolio-strategy-accordion` with single `<optgroup>` `#strategy-selector-select`
    loading immediately on select, Saved Strategies modal/delete, `#btn-seed-strategy-holdings`, and
    saving `MA` + `SMA` + `MMA` sleeves.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#portfolio");
        const checks = {};

        checks.portfolioHashRedirected =
          doc.getElementById("app-tab-portfolios").getAttribute("aria-selected") === "true";

        await goTab(doc, "portfolios");
        const pvaCard = doc.querySelector('[data-widget-id="portfolio_vs_alternatives"]');
        checks.zeroTradeButtonsOnPortfolio =
          pvaCard.querySelectorAll("[data-quick-trade], [data-open-tx-mode]").length === 0;

        // 1. Market strip, headline, and Today's Trade Highlights + popover
        const stripEl = doc.getElementById("portfolio-market-strip");
        const stripCards = stripEl ? stripEl.querySelectorAll(".sparkline-card") : [];
        const stripTickers = Array.from(stripCards).map((c) => c.getAttribute("data-market-ticker"));
        const stripPayloadBySym = new Map(
          (win.WC.state.payload?.market_strip || []).map((q) => [q.ticker, q])
        );
        const allAlignedWithPrevClose = Array.from(stripCards).every((c) => {
          const sym = c.getAttribute("data-market-ticker");
          const q = stripPayloadBySym.get(sym);
          const svg = c.querySelector("svg");
          const line = c.querySelector("svg line");
          if (!q || !svg || !line) return false;
          if (!Array.isArray(q.sparkline_closes) || q.sparkline_closes.length === 0) {
            return c.querySelector("svg polyline") === null && c.querySelector("svg circle") === null;
          }
          const circle = c.querySelector("svg circle");
          if (!circle || !c.querySelector("svg polyline")) return false;
          const refY = Number(line.getAttribute("y1"));
          const endY = Number(circle.getAttribute("cy"));
          const diff = Number(q.last_price) - Number(q.prev_close);
          if (diff > 1e-4) return endY < refY;
          if (diff < -1e-4) return endY > refY;
          return Math.abs(endY - refY) <= 0.2;
        });
        checks.marketStripSparklinesRendered =
          stripCards.length === 5 &&
          ["DIA", "SPY", "QQQ", "^IRX", "^TNX"].every((t) => stripTickers.includes(t)) &&
          allAlignedWithPrevClose;

        const headlineText = doc.getElementById("portfolio-holdings-headline")?.textContent || "";
        checks.holdingsHeadlineShowsTodayAndUnrealized =
          headlineText.includes("Today's ±:") && headlineText.includes("Unrealized ±:");

        const highlightsEl = doc.getElementById("portfolio-trade-highlights");
        const highlightsPopoverBtn = doc.querySelector('[popovertarget="trade-highlights-popover"]');
        const highlightsPopoverEl = doc.getElementById("trade-highlights-popover");
        let tradeHighlightsPopoverToggled = false;
        if (highlightsPopoverBtn && highlightsPopoverEl) {
          highlightsPopoverBtn.click();
          const opened = highlightsPopoverEl.hasAttribute("data-popover-open");
          highlightsPopoverBtn.click();
          const closed = !highlightsPopoverEl.hasAttribute("data-popover-open");
          tradeHighlightsPopoverToggled = opened && closed;
        }
        checks.tradeHighlightsAndPopoverRendered = Boolean(highlightsEl && highlightsPopoverBtn && highlightsPopoverEl) && tradeHighlightsPopoverToggled;

        // 2. Multi-Portfolio CRUD + side-by-side comparison (`#btn-cancel-portfolio-manage` & `[data-close-dialog]`)
        checks.portfolioEditButtonText =
          (doc.getElementById("btn-portfolio-rename")?.textContent || "").trim() === "Edit";
        doc.getElementById("btn-portfolio-new").click();
        await doc.flush();
        checks.portfolioManageDialogOpened = doc.getElementById("portfolio-manage-dialog").open === true;
        checks.portfolioCreateModalCopy =
          doc.getElementById("portfolio-manage-dialog-title")?.textContent.trim() === "New Tracked Portfolio" &&
          doc.getElementById("btn-submit-portfolio-manage")?.textContent.trim() === "Create portfolio";
        const createCheckboxes = Array.from(
          doc.querySelectorAll('#portfolio-manage-accounts-list input[data-portfolio-account-id]')
        );
        checks.createChecklistUncheckedAndEnabled =
          createCheckboxes.length > 0 &&
          createCheckboxes.every((cb) => !cb.checked && !cb.disabled) &&
          (doc.getElementById("portfolio-manage-accounts-list")?.textContent || "").includes("In Primary Portfolio");
        doc.getElementById("btn-cancel-portfolio-manage").click();
        await doc.flush();
        checks.portfolioManageCanceledViaBtn = doc.getElementById("portfolio-manage-dialog").open === false;
        doc.getElementById("btn-portfolio-new").click();
        await doc.flush();
        doc.querySelector('#portfolio-manage-dialog [data-close-dialog]').click();
        await doc.flush();
        checks.portfolioManageClosedViaIcon = doc.getElementById("portfolio-manage-dialog").open === false;

        const basePortCount = doc.querySelectorAll("#portfolio-comparison-section [data-select-portfolio-id]").length;
        doc.getElementById("btn-portfolio-new").click();
        await doc.flush();
        doc.getElementById("portfolio-manage-name-input").value = "Taxable Core";
        submitFormElement(doc.getElementById("portfolio-manage-form"));
        await doc.flush();

        const compRowsAfterCreate = doc.querySelectorAll("#portfolio-comparison-section [data-select-portfolio-id]");
        const activeAfterCreate = doc.getElementById("portfolio-active-select").value;
        const emptyPosText = doc.querySelector('[aria-label="Current investment positions"] tbody')?.textContent || "";
        checks.emptyPortfolioPositionsShowsEditGuidance =
          emptyPosText.includes("No investment accounts are assigned to Taxable Core yet.") &&
          emptyPosText.includes("Click Edit above");
        checks.multiPortfolioCreatedAndCompared =
          basePortCount === 2 &&
          compRowsAfterCreate.length === basePortCount + 1 &&
          activeAfterCreate !== "primary" &&
          (doc.getElementById("portfolio-comparison-section")?.textContent || "").includes("Taxable Core");

        // Switch via side-by-side comparison button -> primary, then via select -> Taxable Core
        doc.querySelector('[data-select-portfolio-id="primary"]').click();
        await doc.flush();
        checks.comparisonSwitchedToPrimary = doc.getElementById("portfolio-active-select").value === "primary";

        const activeSelect = doc.getElementById("portfolio-active-select");
        activeSelect.value = activeAfterCreate;
        activeSelect.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        // Edit Taxable Core -> Growth Sleeve and assign one open investment account
        doc.getElementById("btn-portfolio-rename").click();
        await doc.flush();
        checks.portfolioEditModalCopy =
          doc.getElementById("portfolio-manage-dialog-title")?.textContent.trim() === "Edit Tracked Portfolio" &&
          doc.getElementById("btn-submit-portfolio-manage")?.textContent.trim() === "Save changes";
        const secEditFirstCb = doc.querySelector('#portfolio-manage-accounts-list input[data-portfolio-account-id]');
        const assignedAcctId = Number(secEditFirstCb?.getAttribute("data-portfolio-account-id") || 0);
        if (secEditFirstCb) secEditFirstCb.checked = true;
        doc.getElementById("portfolio-manage-name-input").value = "Growth Sleeve";
        submitFormElement(doc.getElementById("portfolio-manage-form"));
        await doc.flush();
        const secAcctsAfterAssign = (win.WC.state.payload?.portfolios_comparison || []).find(
          (p) => String(p.id) === String(activeAfterCreate)
        )?.account_ids || [];
        checks.portfolioRenamed =
          (doc.getElementById("portfolio-comparison-section")?.textContent || "").includes("Growth Sleeve") &&
          assignedAcctId > 0 &&
          secAcctsAfterAssign.includes(assignedAcctId);

        // Edit Primary Portfolio: primary accounts checked+disabled, assignedAcctId unchecked+enabled -> pull back to Primary
        doc.querySelector('[data-select-portfolio-id="primary"]').click();
        await doc.flush();
        doc.getElementById("btn-portfolio-rename").click();
        await doc.flush();
        const primaryCheckboxes = Array.from(
          doc.querySelectorAll('#portfolio-manage-accounts-list input[data-portfolio-account-id]')
        );
        const pullBackCb = primaryCheckboxes.find(
          (cb) => Number(cb.getAttribute("data-portfolio-account-id")) === assignedAcctId
        );
        const otherPrimaryCbs = primaryCheckboxes.filter((cb) => cb !== pullBackCb);
        checks.editPrimaryLocksPrimaryAndEnablesSecondary =
          Boolean(pullBackCb && !pullBackCb.checked && !pullBackCb.disabled) &&
          otherPrimaryCbs.length > 0 &&
          otherPrimaryCbs.every((cb) => cb.checked && cb.disabled);
        if (pullBackCb) pullBackCb.checked = true;
        submitFormElement(doc.getElementById("portfolio-manage-form"));
        await doc.flush();
        const primaryAcctsAfterPull = (win.WC.state.payload?.portfolios_comparison || []).find(
          (p) => String(p.id) === "primary"
        )?.account_ids || [];
        checks.editPrimaryPulledAccountBack = primaryAcctsAfterPull.includes(assignedAcctId);

        // Switch back to Growth Sleeve and delete via #confirm-delete-dialog (Cancel preserves, Confirm deletes)
        doc.querySelector(`[data-select-portfolio-id="${activeAfterCreate}"]`).click();
        await doc.flush();
        doc.getElementById("btn-portfolio-delete").click();
        await new Promise((r) => setTimeout(r, 10));
        doc.getElementById("btn-cancel-confirm-delete").click();
        await doc.flush();
        checks.cancelDeletePortfolioPreserved =
          doc.querySelectorAll("#portfolio-comparison-section [data-select-portfolio-id]").length === basePortCount + 1;

        doc.getElementById("btn-portfolio-delete").click();
        await new Promise((r) => setTimeout(r, 10));
        doc.getElementById("btn-confirm-delete-entity").click();
        await doc.flush();
        checks.confirmedDeletePortfolioRemoved =
          doc.querySelectorAll("#portfolio-comparison-section [data-select-portfolio-id]").length === basePortCount &&
          doc.getElementById("portfolio-active-select").value === "primary";

        // 3. Synchronized 3-panel Plotly chart (`yaxis`, `yaxis2`, `yaxis3`), scale pills, range pills & zoom relayout
        await Promise.resolve();
        const portHost = doc.getElementById("portfolio-equity-chart");
        const portPlotInit = portHost.__plotlyCall;
        checks.portfolioChartDefaultLog = portPlotInit?.yType === "log";
        checks.portfolioChartTriPanelLayout =
          Boolean(portPlotInit?.layout?.yaxis) &&
          Boolean(portPlotInit?.layout?.yaxis2) &&
          Boolean(portPlotInit?.layout?.yaxis3) &&
          portPlotInit.layout.yaxis2.type === "linear" &&
          portPlotInit.layout.yaxis2.ticksuffix === "%" &&
          portPlotInit.layout.yaxis3.type === "linear" &&
          portPlotInit.layout.yaxis3.ticksuffix === "%" &&
          portPlotInit.layout.hovermode === "x unified" &&
          portPlotInit.layout.xaxis?.anchor === "y3" &&
          (portPlotInit.layout.yaxis?.title?.text || "").includes("10,000") &&
          (portPlotInit.traces || []).some((tr) => tr.yaxis === "y" && tr.xaxis === "x") &&
          (portPlotInit.traces || []).some(
            (tr) => tr.yaxis === "y2" && tr.xaxis === "x" && (tr.y || []).every((v) => v <= 0 && v >= -100)
          ) &&
          (portPlotInit.traces || []).some(
            (tr) => tr.yaxis === "y3" && tr.xaxis === "x" && (tr.y || []).every((v) => v >= 0 && v <= 100)
          );

        doc.querySelector('[data-portfolio-scale="linear"]').click();
        await doc.flush();
        const portPlotLin = doc.getElementById("portfolio-equity-chart").__plotlyCall;
        checks.portfolioChartToggledLinear =
          portPlotLin?.yType === "linear" && portPlotLin?.layout?.yaxis2?.type === "linear";
        doc.querySelector('[data-portfolio-scale="log"]').click();
        await doc.flush();

        let backtestCalls = [];
        fetchHook = async (urlStr) => {
          if (String(urlStr).includes("/api/portfolio/backtest")) backtestCalls.push(String(urlStr));
        };
        doc.querySelector('[data-portfolio-range="5y"]').click();
        await doc.flush();
        checks.range5yFetchedBacktest = backtestCalls.some((u) => u.includes("start=") && u.includes("end="));

        // Debounced plotly_relayout zoom
        await Promise.resolve();
        const callsBeforeZoom = backtestCalls.length;
        doc.getElementById("portfolio-equity-chart").emitPlotly("plotly_relayout", {
          "xaxis.range[0]": "2018-01-01",
          "xaxis.range[1]": "2022-12-31",
        });
        await new Promise((r) => setTimeout(r, 320));
        await doc.flush();
        checks.zoomRelayoutFetchedBacktest =
          backtestCalls.length > callsBeforeZoom &&
          backtestCalls.some((u) => u.includes("start=2018-01-01") && u.includes("end=2022-12-31"));

        doc.getElementById("btn-portfolio-reset-zoom").click();
        await doc.flush();
        fetchHook = null;
        checks.resetZoomRestoredMax = doc.querySelector('[data-portfolio-range="max"].is-active') !== null;

        // Exercise `button[popovertarget=portfolio-execution-popover]` toggle open/closed
        const execPopBtn = doc.querySelector('button[popovertarget="portfolio-execution-popover"]');
        const execPopEl = doc.getElementById("portfolio-execution-popover");
        let execPopToggled = false;
        if (execPopBtn && execPopEl) {
          execPopBtn.click();
          const opened = execPopEl.hasAttribute("data-popover-open");
          execPopBtn.click();
          const closed = !execPopEl.hasAttribute("data-popover-open");
          execPopToggled = opened && closed;
        }
        checks.executionPopoverToggled = execPopToggled;

        // 4. Current Investment Positions table includes Today's ± & Unrealized ± + account filter
        const posTableHeaders = Array.from(
          doc.querySelectorAll('[aria-label="Current investment positions"] thead th')
        ).map((th) => th.textContent.trim());
        checks.positionsTableHasTodayAndUnrealizedCols =
          posTableHeaders.includes("Today's ±") && posTableHeaders.includes("Unrealized ±");

        const posFilter = doc.getElementById("portfolio-positions-account-filter");
        const targetPosAcct =
          Array.from(posFilter.querySelectorAll("option")).find((o) => o.value && o.value !== "all")?.value || "4";
        posFilter.value = targetPosAcct;
        posFilter.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.filteredPositionsToAccount =
          Boolean(targetPosAcct) &&
          doc.getElementById("portfolio-positions-account-filter").value === targetPosAcct;

        // 5. Collapsible Strategy Builder + single <optgroup> #strategy-selector-select
        const stratAcc = doc.getElementById("portfolio-strategy-accordion");
        checks.strategyAccordionCollapsedByDefault = Boolean(stratAcc && !stratAcc.open);
        stratAcc.querySelector("summary").click();
        await doc.flush();
        checks.strategyAccordionOpened = Boolean(doc.getElementById("portfolio-strategy-accordion").open);

        const trendGuideText = doc.getElementById("portfolio-trend-guide").textContent;
        checks.trendGuideExplainsAllFourRules =
          trendGuideText.includes("Buy & Hold") &&
          trendGuideText.includes("50/200-Day Moving Average") &&
          trendGuideText.includes("Single Moving Average (SMA)") &&
          trendGuideText.includes("Multi-Moving Average (MMA)");

        // Seed from current holdings -> populates actual tickers & inline status banner
        doc.getElementById("btn-seed-strategy-holdings").click();
        await doc.flush();
        checks.seedHoldingsBannerShown =
          doc.getElementById("strategy-inline-status").textContent.includes("Seeded");

        let stratSel = doc.getElementById("strategy-selector-select");
        checks.strategySelectorCustomSleevesLabel =
          stratSel.querySelector('option[value=""]')?.textContent === "Custom sleeves";
        checks.strategySelectorHasOptgroups =
          stratSel.querySelector('optgroup[label="Built-in Templates"]') !== null &&
          stratSel.querySelector('optgroup[label="Saved Strategies"]') !== null;
        checks.noBondlessInPresets = !stratSel
          .querySelectorAll("option")
          .some((o) => o.textContent.toLowerCase().includes("bondless") || String(o.value || "").includes("bondless"));

        // Selecting a template loads immediately on change (no Apply button)
        stratSel.value = "preset:trend_60_40_mma";
        stratSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.loadedTrend6040MmaPreset =
          doc.getElementById("strategy-inline-status").textContent.includes("Classic 60/40 (Multi-Moving Average)");

        stratSel = doc.getElementById("strategy-selector-select");
        stratSel.value = "preset:permanent_portfolio_mma";
        stratSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.loadedPermanentPortfolioPreset =
          doc.querySelectorAll("#strategy-sleeves-tbody tr").length === 4 &&
          doc.getElementById("strategy-inline-status").textContent.includes("Permanent Portfolio (Multi-Moving Average)");

        // Save Strategy modal: `[data-close-dialog]` and `#btn-cancel-save-strategy` leave saved strategies untouched; Confirm saves via POST /api/saved-strategies
        doc.getElementById("btn-open-save-strategy").click();
        await doc.flush();
        checks.saveStrategyModalOpened = doc.getElementById("save-strategy-dialog").open === true;
        doc.querySelector('#save-strategy-dialog [data-close-dialog]').click();
        await doc.flush();
        checks.saveStrategyClosedViaIcon = doc.getElementById("save-strategy-dialog").open === false;
        doc.getElementById("btn-open-save-strategy").click();
        await doc.flush();
        doc.getElementById("save-strategy-name-input").value = "Should Not Save";
        doc.getElementById("btn-cancel-save-strategy").click();
        await doc.flush();
        checks.cancelSaveStrategyLeftEmpty =
          doc.getElementById("save-strategy-dialog").open === false &&
          doc.getElementById("strategy-selector-select").querySelectorAll('option[value^="saved:"]').length === 0;

        doc.getElementById("btn-open-save-strategy").click();
        await doc.flush();
        doc.getElementById("save-strategy-name-input").value = "Custom Permanent Plan";
        doc.getElementById("btn-confirm-save-strategy").click();
        await doc.flush();
        let savedSel = doc.getElementById("strategy-selector-select");
        const savedOpts = savedSel.querySelectorAll('option[value^="saved:"]');
        const savedOpt = savedOpts.find((o) => o.textContent.includes("Custom Permanent Plan"));
        checks.savedStrategyAddedToDropdown = Boolean(savedOpt);

        // Selecting a saved strategy loads its sleeves into the Target Portfolio builder immediately
        savedSel.value = "preset:classic_60_40_bh";
        savedSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        savedSel = doc.getElementById("strategy-selector-select");
        savedSel.value = savedOpt.value;
        savedSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.selectingSavedStrategyLoadsSleeves =
          doc.querySelectorAll("#strategy-sleeves-tbody tr").length === 4 &&
          doc.getElementById("strategy-inline-status").textContent.includes("Custom Permanent Plan");

        // Delete saved strategy via #confirm-delete-dialog (Cancel preserves, Confirm deletes)
        doc.getElementById("btn-delete-saved-strategy").click();
        await new Promise((r) => setTimeout(r, 10));
        doc.getElementById("btn-cancel-confirm-delete").click();
        await doc.flush();
        checks.cancelDeleteSavedStrategyPreserved =
          doc.getElementById("strategy-selector-select").querySelectorAll('option[value^="saved:"]').length === 1;

        doc.getElementById("btn-delete-saved-strategy").click();
        await new Promise((r) => setTimeout(r, 10));
        doc.getElementById("btn-confirm-delete-entity").click();
        await doc.flush();
        checks.confirmedDeleteSavedStrategyRemoved =
          doc.getElementById("strategy-selector-select").querySelectorAll('option[value^="saved:"]').length === 0;

        // Re-apply Classic 60/40 MMA before sleeve editing assertions below
        stratSel = doc.getElementById("strategy-selector-select");
        stratSel.value = "preset:trend_60_40_mma";
        stratSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        // Add sleeve -> defaults to `"none"` (`Buy & Hold`)
        doc.getElementById("btn-add-strategy-sleeve").click();
        await doc.flush();
        let sleeveRows = doc.querySelectorAll("#strategy-sleeves-tbody tr");
        const addedRow = sleeveRows[sleeveRows.length - 1];
        checks.addedSleeveDefaultsToBuyAndHold =
          addedRow.querySelector('[data-sleeve-field="trend_rule"]').value === "none";

        // Remove & re-add, configure VTI (50% MMA), BND (40% MA), GLD (10% SMA), and Save!
        addedRow.querySelector("[data-remove-sleeve-idx]").click();
        await doc.flush();
        doc.getElementById("btn-add-strategy-sleeve").click();
        await doc.flush();
        sleeveRows = doc.querySelectorAll("#strategy-sleeves-tbody tr");
        sleeveRows[0].querySelector('[data-sleeve-field="target_weight_pct"]').value = "50";
        sleeveRows[0].querySelector('[data-sleeve-field="target_weight_pct"]').dispatchEvent(new MiniEvent("input"));
        sleeveRows[1].querySelector('[data-sleeve-field="trend_rule"]').value = "MA";
        sleeveRows[1].querySelector('[data-sleeve-field="trend_rule"]').dispatchEvent(new MiniEvent("change"));
        const lastSleeve = sleeveRows[sleeveRows.length - 1];
        lastSleeve.querySelector('[data-sleeve-field="ticker"]').value = "GLD";
        lastSleeve.querySelector('[data-sleeve-field="ticker"]').dispatchEvent(new MiniEvent("input"));
        lastSleeve.querySelector('[data-sleeve-field="target_weight_pct"]').value = "10.12";
        lastSleeve.querySelector('[data-sleeve-field="target_weight_pct"]').dispatchEvent(new MiniEvent("input"));
        lastSleeve.querySelector('[data-sleeve-field="trend_rule"]').value = "SMA";
        lastSleeve.querySelector('[data-sleeve-field="trend_rule"]').dispatchEvent(new MiniEvent("change"));

        // Unified ±0.10% weight-sum check rejects 100.12% client-side before hitting server
        doc.getElementById("btn-save-portfolio-strategy").click();
        await doc.flush();
        const err10012Text = doc.getElementById("strategy-inline-error").textContent;
        checks.rejected100Point12WeightSum =
          err10012Text.includes("must sum to 100.0%") && err10012Text.includes("100.1%");

        lastSleeve.querySelector('[data-sleeve-field="target_weight_pct"]').value = "10";
        lastSleeve.querySelector('[data-sleeve-field="target_weight_pct"]').dispatchEvent(new MiniEvent("input"));
        doc.getElementById("btn-save-portfolio-strategy").click();
        await doc.flush();
        const stratText = doc.querySelector('[data-widget-id="portfolio_vs_alternatives"]').textContent;
        checks.savedTargetStrategy =
          stratText.includes("GLD") &&
          stratText.includes("50/200-Day Moving Average") &&
          stratText.includes("Single Moving Average (SMA)") &&
          stratText.includes("Multi-Moving Average (MMA)");

        // Verify Today's Trade Highlights matches server allocation_drift.rows signal changes
        const dashAfterSave = await (await appFetch("/api/dashboard")).json();
        const pva = dashAfterSave.widgets.portfolio_vs_alternatives;
        const expectedChanges = (pva.allocation_drift?.rows || []).filter((r) => Boolean(r.signal_changed_today));
        checks.tradeHighlightsMatchesBackend =
          (pva.trade_highlights || []).length === expectedChanges.length &&
          (pva.trade_highlights || []).every((h) => h.signal_changed_today === true && Math.abs(h.latest_signal - h.prev_signal) > 1e-4);

        // Exercise `Summary | By Tax Bucket` (`[data-drift-view]`) and `#btn-drift-tax-buckets-info` popover
        const driftInfoBtn = doc.getElementById("btn-drift-tax-buckets-info");
        const driftInfoPop = doc.getElementById("drift-tax-buckets-popover");
        driftInfoBtn.click();
        const driftPopOpened = Boolean(driftInfoPop && driftInfoPop.hasAttribute("data-popover-open"));
        driftInfoBtn.click();
        const driftPopClosed = Boolean(driftInfoPop && !driftInfoPop.hasAttribute("data-popover-open"));
        checks.driftInfoPopoverToggled = driftPopOpened && driftPopClosed;

        doc.querySelector('[data-drift-view="tax_buckets"]').click();
        await doc.flush();
        const driftTblText = doc.getElementById("portfolio-drift-table")?.textContent || "";
        checks.driftTaxBucketsViewRendered =
          doc.querySelector('[data-drift-view="tax_buckets"]')?.getAttribute("aria-pressed") === "true" &&
          driftTblText.includes("Taxable") &&
          driftTblText.includes("Traditional") &&
          driftTblText.includes("Roth") &&
          driftTblText.includes("HSA") &&
          driftTblText.includes("Portfolio Total");

        doc.querySelector('[data-drift-view="summary"]').click();
        await doc.flush();
        const summaryDriftHeaders = Array.from(
          doc.querySelectorAll("#portfolio-drift-table thead th")
        ).map((th) => th.textContent.trim());
        checks.driftReturnedToSummaryView =
          doc.querySelector('[data-drift-view="summary"]')?.getAttribute("aria-pressed") === "true" &&
          summaryDriftHeaders.length === 6 &&
          summaryDriftHeaders.includes("Base Target %") &&
          summaryDriftHeaders.includes("Signal Target Today") &&
          !summaryDriftHeaders.includes("Today's Signal");

        // 6. Lazy-loaded Strategy Positions, Exit Triggers & Trade History (`#portfolio-trade-history-accordion`)
        const tradeHistAcc = doc.getElementById("portfolio-trade-history-accordion");
        const accSummaryText = tradeHistAcc?.querySelector("summary")?.textContent || "";
        const preExpandBodyText = doc.getElementById("portfolio-trade-history-tbody")?.textContent || "";
        checks.tradeHistoryCollapsedAndLazyBeforeOpen =
          Boolean(tradeHistAcc && !tradeHistAcc.open) &&
          accSummaryText.includes("Strategy Positions, Exit Triggers & Trade History") &&
          preExpandBodyText.includes("Expand this section to load");

        tradeHistAcc.querySelector("summary").click();
        await doc.flush();
        const apiTradeRes = await (await appFetch("/api/portfolio/trades?portfolio_id=primary")).json();
        const tradeTableHeaders = Array.from(
          doc.querySelectorAll("#portfolio-trade-history-table thead th")
        ).map((th) => th.textContent.trim());
        const renderedAllRows = doc.querySelectorAll("#portfolio-trade-history-tbody tr[data-trade-history-kind]");
        const renderedSweepRows = doc.querySelectorAll(
          '#portfolio-trade-history-tbody tr[data-trade-history-kind="sweep"]'
        );
        const renderedTradeRows = doc.querySelectorAll(
          '#portfolio-trade-history-tbody tr[data-trade-history-kind="trade"]'
        );
        const openTrendRowsWithTrigger = (apiTradeRes.trades || []).filter(
          (r) => r.trade_type === "OPEN" && r.trend_rule !== "none" && r.exit_trigger_price !== null
        );
        const tbodyText = doc.getElementById("portfolio-trade-history-tbody")?.textContent || "";
        checks.tradeHistoryLazyLoadedTradesAndSweeps =
          Boolean(doc.getElementById("portfolio-trade-history-accordion")?.open) &&
          tradeTableHeaders.some((h) => h.startsWith("Exit Trigger")) &&
          renderedAllRows.length === (apiTradeRes.trades || []).length &&
          renderedTradeRows.length > 0 &&
          renderedSweepRows.length > 0 &&
          openTrendRowsWithTrigger.length > 0 &&
          tbodyText.includes("Sweep interest") &&
          (tbodyText.includes("Trailing Stop") || tbodyText.includes("Trend"));

        const kindFilterSel = doc.getElementById("portfolio-trade-history-kind-filter");
        kindFilterSel.value = "active";
        kindFilterSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const activeRenderedRows = Array.from(
          doc.querySelectorAll("#portfolio-trade-history-tbody tr[data-trade-history-active]")
        );
        const onlyActiveMatches =
          activeRenderedRows.length === Number(apiTradeRes.summary?.active_rows || 0) &&
          activeRenderedRows.length > 0 &&
          activeRenderedRows.every((tr) => tr.getAttribute("data-trade-history-active") === "true");

        kindFilterSel.value = "sweeps";
        kindFilterSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const onlySweepsCount = doc.querySelectorAll("#portfolio-trade-history-tbody tr[data-trade-history-kind]").length;
        const onlySweepsAllMatch = Array.from(
          doc.querySelectorAll("#portfolio-trade-history-tbody tr[data-trade-history-kind]")
        ).every((tr) => tr.getAttribute("data-trade-history-kind") === "sweep");

        kindFilterSel.value = "trades";
        kindFilterSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const onlyTradesAllMatch = Array.from(
          doc.querySelectorAll("#portfolio-trade-history-tbody tr[data-trade-history-kind]")
        ).every((tr) => tr.getAttribute("data-trade-history-kind") === "trade");

        const sleeveFilterSel = doc.getElementById("portfolio-trade-history-sleeve-filter");
        sleeveFilterSel.value = "GLD";
        sleeveFilterSel.dispatchEvent(new MiniEvent("change"));
        kindFilterSel.value = "all";
        kindFilterSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const expectedGldCount = (apiTradeRes.trades || []).filter((t) => t.sleeve_ticker === "GLD").length;
        const gldRowsCount = doc.querySelectorAll("#portfolio-trade-history-tbody tr[data-trade-history-kind]").length;
        sleeveFilterSel.value = "all";
        sleeveFilterSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        checks.tradeHistoryFiltersByKindAndSleeve =
          onlyActiveMatches &&
          onlySweepsCount === renderedSweepRows.length &&
          onlySweepsAllMatch &&
          onlyTradesAllMatch &&
          expectedGldCount > 0 &&
          gldRowsCount === expectedGldCount;

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )

    assert res["httpErrors"] == []
    for k, val in res["checks"].items():
        assert val is True, f"Check {k!r} failed: got {val!r}"


def test_portfolio_edit_modal_account_assignment_closed_accounts_and_409(
    live_gui_server: str, tmp_path: Path
):
    """
    Verifies Step 0 portfolio account assignment checklist details:
      1. Closed investment accounts appear ONLY when editing a secondary portfolio that owns them
         (never on Create or Edit of Primary Portfolio).
      2. Unchecking an account in a secondary portfolio moves it back to Primary Portfolio.
      3. An HTTP 409 version conflict on PATCH /api/portfolios/{id} refreshes `#portfolio-manage-version`
         while preserving user checkbox selections for immediate retry.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        const checks = {};

        // Create an open investment account, a closed primary investment account, and a closed secondary account
        const openTax = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "GUI Open Taxable", account_type: "taxable", owner: "person_1" }),
        })).json();
        const closedPrimary = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "GUI Closed Primary", account_type: "roth", owner: "person_1", is_closed: true }),
        })).json();
        const secPort = await (await appFetch("/api/portfolios", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Secondary Audit", account_ids: [openTax.id] }),
        })).json();
        const closedSecondary = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "GUI Closed Secondary", account_type: "traditional", owner: "person_1", portfolio_id: secPort.id, is_closed: true }),
        })).json();

        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await goTab(doc, "portfolios");

        // Create mode excludes both closed accounts
        doc.getElementById("btn-portfolio-new").click();
        await doc.flush();
        const createIds = Array.from(
          doc.querySelectorAll('#portfolio-manage-accounts-list input[data-portfolio-account-id]')
        ).map((el) => Number(el.getAttribute("data-portfolio-account-id")));
        checks.createExcludesClosed =
          createIds.includes(openTax.id) &&
          !createIds.includes(closedPrimary.id) &&
          !createIds.includes(closedSecondary.id);
        doc.getElementById("btn-cancel-portfolio-manage").click();
        await doc.flush();

        // Edit Primary excludes both closed accounts
        doc.querySelector('[data-select-portfolio-id="primary"]').click();
        await doc.flush();
        doc.getElementById("btn-portfolio-rename").click();
        await doc.flush();
        const primIds = Array.from(
          doc.querySelectorAll('#portfolio-manage-accounts-list input[data-portfolio-account-id]')
        ).map((el) => Number(el.getAttribute("data-portfolio-account-id")));
        checks.editPrimaryExcludesClosed =
          primIds.includes(openTax.id) &&
          !primIds.includes(closedPrimary.id) &&
          !primIds.includes(closedSecondary.id);
        doc.getElementById("btn-cancel-portfolio-manage").click();
        await doc.flush();

        // Edit Secondary includes its own closed account (checked) + excludes primary's closed account
        doc.querySelector(`[data-select-portfolio-id="${secPort.id}"]`).click();
        await doc.flush();
        doc.getElementById("btn-portfolio-rename").click();
        await doc.flush();
        const secIds = Array.from(
          doc.querySelectorAll('#portfolio-manage-accounts-list input[data-portfolio-account-id]')
        ).map((el) => Number(el.getAttribute("data-portfolio-account-id")));
        const openTaxCb = doc.querySelector(`#portfolio-manage-accounts-list input[data-portfolio-account-id="${openTax.id}"]`);
        const closedSecCb = doc.querySelector(`#portfolio-manage-accounts-list input[data-portfolio-account-id="${closedSecondary.id}"]`);
        checks.editSecondaryIncludesOwnedClosedOnly =
          secIds.includes(openTax.id) &&
          secIds.includes(closedSecondary.id) &&
          !secIds.includes(closedPrimary.id) &&
          Boolean(openTaxCb?.checked) &&
          Boolean(closedSecCb?.checked) &&
          (doc.getElementById("portfolio-manage-accounts-list")?.textContent || "").includes("Hidden");

        // Uncheck openTax AND trigger OOB 409 conflict before submitting
        openTaxCb.checked = false;
        const secV2 = await (await appFetch(`/api/portfolios/${encodeURIComponent(secPort.id)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Secondary Audit OOB", expected_version: secPort.version }),
        })).json();
        submitFormElement(doc.getElementById("portfolio-manage-form"));
        await doc.flush();
        const cbAfter409 = doc.querySelector(`#portfolio-manage-accounts-list input[data-portfolio-account-id="${openTax.id}"]`);
        const errBannerAfter409 = doc.querySelector("#portfolio-manage-form [data-dialog-error]");
        checks.conflictRefreshedVersionAndPreservedCheckbox =
          doc.getElementById("portfolio-manage-dialog").open === true &&
          doc.getElementById("portfolio-manage-version").value === String(secV2.version) &&
          Boolean(errBannerAfter409 && !errBannerAfter409.hidden) &&
          Boolean(cbAfter409) &&
          cbAfter409.checked === false;

        // Retry submit -> openTax moves back to Primary Portfolio, closedSecondary stays in secPort
        submitFormElement(doc.getElementById("portfolio-manage-form"));
        await doc.flush();
        const acctsFinal = await (await appFetch("/api/accounts")).json();
        const openTaxFinal = acctsFinal.find((a) => a.id === openTax.id);
        const closedSecFinal = acctsFinal.find((a) => a.id === closedSecondary.id);
        checks.retryMovedUncheckedToPrimaryAndRetainedClosed =
          doc.getElementById("portfolio-manage-dialog").open === false &&
          openTaxFinal?.portfolio_id === "primary" &&
          closedSecFinal?.portfolio_id === secPort.id;

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    for k, val in res["checks"].items():
        assert val is True, f"Check {k!r} failed: got {val!r}"


def test_qcd_ytd_tracker_actual_returns_and_wash_sale_gui(
    live_gui_server: str, tmp_path: Path
):
    """
    Exercises QCD, YTD tax action tracker, actual returns, and wash-sale UI controls end-to-end:
    1. `#capex-edit-dialog` `#capex-edit-funding-source` (`standard` vs. `qcd`) + conditional `#capex-edit-owner`,
       `QCD · <Owner>` badge in `Big Purchases & Replacements`, `"Big Purchases & Planned QCDs"` diamond markers
       on `#decum-spending-chart`, and `"QCD (Tax-Free RMD)"` bar trace on `#decum-cashflows-chart`.
    2. Conditional `#ytd-tax-action-tracker` (`<progress class="ytd-tax-progress-bar">`) across Stages 1–5
       (hidden when all targets & YTD amounts are `$0`, visible when active, and 1-click `[data-drill-tax-action]`
       drilling to `Accounts` filtered to YTD + category).
    3. `Strategy Backtest | My Actual Returns` (`[data-portfolio-perf-view]`), scope pills (`[data-actual-returns-scope]`),
       window pills (`[data-actual-returns-range]`), `#actual-returns-info-popover`, `#portfolio-actual-returns-chart`,
       and `#actual-returns-metrics-tbody`.
    4. Forward-looking 30-day Wash-Sale badges + `[data-wash-sale-popover]` + `#portfolio-wash-sale-cooling-banner`
       on `Portfolios`, with `0` wash-sale badges cluttering `Accounts`.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#projections");
        const checks = {};
        const todayIso = win.WC.fmt.todayIsoLocal();
        const curYr = Number(todayIso.slice(0, 4));
        const daysAgoIso = (n) =>
          new Intl.DateTimeFormat("en-CA", {
            timeZone: "America/New_York",
            year: "numeric",
            month: "2-digit",
            day: "2-digit",
          }).format(new Date(Date.now() - n * 86400000));

        // 1. Create a brand-new clean household file to verify YTD tracker hides when all targets & YTD == $0
        await appFetch("/api/datafiles", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ display_name: "Phase 3 Household" }),
        });
        await appFetch("/api/profile", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            person_1_name: "Arthur",
            birth_year: curYr - 42,
            is_retired: false,
            retirement_age: 62,
            has_partner: true,
            person_2_name: "Helen",
            spouse_birth_year: curYr - 40,
            spouse_is_retired: false,
            spouse_retirement_age: 62,
            filing_status: "married_filing_jointly",
            household_size: 2,
            mc_runs: 50,
          }),
        });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();
        await goTab(doc, "projections");
        checks.trackerHiddenWhenAllZeroInStage1 =
          doc.getElementById("ytd-tax-action-tracker") === null;

        // 2. Switch to Age 75/72 retired Stage 5 household + IRA + Taxable + Roth accounts
        const iraResp = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Arthur Rollover IRA", account_type: "traditional", owner: "person_1" }),
        })).json();
        const rothResp = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Helen Roth IRA", account_type: "roth", owner: "person_2" }),
        })).json();
        const taxResp = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Joint Taxable", account_type: "taxable", owner: "joint" }),
        })).json();

        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: iraResp.id,
            posted_date: `${curYr - 1}-10-15`,
            tx_type: "opening_cash",
            payee: "Opening IRA",
            amount: 850000,
            category: "opening",
          }),
        });
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: iraResp.id,
            posted_date: todayIso,
            tx_type: "cash_out",
            payee: "Community Foundation QCD",
            amount: -5000,
            category: "qcd",
          }),
        });
        // Seed taxable VTI unrealized loss + Roth DRIP + QQQ realized loss sale within 30 days
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: taxResp.id,
            posted_date: `${curYr - 1}-06-10`,
            tx_type: "opening_cash",
            payee: "Opening Taxable Cash",
            amount: 300000,
            category: "opening",
          }),
        });
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: taxResp.id,
            posted_date: daysAgoIso(90),
            tx_type: "buy",
            payee: "Buy VTI High",
            ticker: "VTI",
            shares_delta: 20,
            price_per_share: 950,
            amount: -19000,
          }),
        });
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: rothResp.id,
            posted_date: daysAgoIso(8),
            tx_type: "reinvest_div",
            payee: "VTI DRIP",
            ticker: "VTI",
            shares_delta: 0.5,
            price_per_share: 260,
            amount: 0,
          }),
        });
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: taxResp.id,
            posted_date: daysAgoIso(55),
            tx_type: "buy",
            payee: "Buy QQQ High",
            ticker: "QQQ",
            shares_delta: 10,
            price_per_share: 1200,
            amount: -12000,
          }),
        });
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: taxResp.id,
            posted_date: daysAgoIso(10),
            tx_type: "sell",
            payee: "Sell QQQ Loss",
            ticker: "QQQ",
            shares_delta: -10,
            price_per_share: 400,
            amount: 4000,
          }),
        });

        await appFetch("/api/profile", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            birth_year: curYr - 75,
            is_retired: true,
            retirement_age: 65,
            spouse_birth_year: curYr - 73,
            spouse_is_retired: true,
            spouse_retirement_age: 65,
          }),
        });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();
        await goTab(doc, "projections");

        // 3. Open `#capex-edit-dialog`, select `funding_source = "qcd"` & `owner = "person_1"`, and save Planned QCD
        doc.getElementById("btn-open-add-capex").click();
        await doc.flush();
        checks.ownerHiddenByDefaultOnStandard =
          doc.getElementById("capex-edit-owner-wrap")?.hidden === true;

        const fundSel = doc.getElementById("capex-edit-funding-source");
        fundSel.value = "qcd";
        fundSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.ownerShownWhenQcdSelected =
          doc.getElementById("capex-edit-owner-wrap")?.hidden === false;

        const ownSel = doc.getElementById("capex-edit-owner");
        ownSel.value = "person_1";
        ownSel.dispatchEvent(new MiniEvent("change"));
        doc.getElementById("capex-edit-name").value = "Annual Food Bank QCD";
        doc.getElementById("capex-edit-cost").value = "-15000";
        doc.getElementById("capex-edit-target-date").value = `${curYr}-12-15`;
        doc.getElementById("capex-edit-recurrence").value = "1";
        await submitFormElement(
          doc.getElementById("capex-edit-form"),
          doc.getElementById("btn-submit-capex-dialog")
        );
        await doc.flush();

        const capexSecTxt = doc.querySelector('[data-widget-id="capex_register"]')?.textContent || "";
        checks.plannedQcdBadgeRenderedInCapexTable =
          capexSecTxt.includes("Annual Food Bank QCD") && capexSecTxt.includes("QCD · Arthur");

        const spendPlotTraces = doc.getElementById("decum-spending-chart")?.__plotlyCall?.traces || [];
        const cashPlotTraces = doc.getElementById("decum-cashflows-chart")?.__plotlyCall?.traces || [];
        checks.qcdRenderedOnSpendingAndCashflowCharts =
          spendPlotTraces.some((tr) => String(tr.name || "").includes("Planned QCDs")) &&
          cashPlotTraces.some((tr) => tr.name === "QCD (Tax-Free RMD)");

        // 4. Verify `#ytd-tax-action-tracker` progress bars + 1-click drilldown to `Accounts`
        const trackerEl = doc.getElementById("ytd-tax-action-tracker");
        const progressBars = trackerEl ? trackerEl.querySelectorAll("progress.ytd-tax-progress-bar") : [];
        checks.ytdTrackerRendersAccessibleProgressBars =
          Boolean(trackerEl) &&
          progressBars.length >= 2 &&
          Array.from(progressBars).every(
            (pb) => Boolean(pb.getAttribute("aria-label")) && !pb.hasAttribute("tabindex") && pb.textContent === ""
          );

        const qcdDrillBtn = trackerEl?.querySelector('[data-drill-tax-action="cat:qcd"]');
        checks.qcdDrillButtonPresent = Boolean(qcdDrillBtn);
        qcdDrillBtn.click();
        await doc.flush();
        checks.qcdDrillNavigatedToAccountsFiltered =
          win.WC.state.activeTab === "accounts" &&
          doc.getElementById("register-category-filter")?.value === "exact:qcd" &&
          doc.querySelectorAll(".wash-sale-badge").length === 0;

        // 5. Switch to `Portfolios`: test Wash-Sale badges/popover + `My Actual Returns` toggle/scope/range/popover
        await goTab(doc, "portfolios");
        await doc.flush();
        const coolingBanner = doc.getElementById("portfolio-wash-sale-cooling-banner");
        const wsPopBtn = doc.querySelector("[data-wash-sale-popover]");
        let wsPopoverToggled = false;
        if (wsPopBtn) {
          const targetId = wsPopBtn.getAttribute("popovertarget");
          const popEl = doc.getElementById(targetId);
          wsPopBtn.click();
          const opened = Boolean(popEl && popEl.hasAttribute("data-popover-open"));
          wsPopBtn.click();
          const closed = Boolean(popEl && !popEl.hasAttribute("data-popover-open"));
          wsPopoverToggled = opened && closed;
        }
        checks.washSaleCoolingBannerAndPopoverRenderedOnPortfolios =
          Boolean(coolingBanner && coolingBanner.textContent.includes("QQQ")) &&
          Boolean(wsPopBtn) &&
          wsPopoverToggled;

        // Switch to `My Actual Returns`
        doc.querySelector('[data-portfolio-perf-view="actual"]').click();
        await doc.flush();
        const actChartTraces = doc.getElementById("portfolio-actual-returns-chart")?.__plotlyCall?.traces || [];
        checks.actualReturnsViewRenderedWithMatchedBenchmarks =
          actChartTraces.some((tr) => tr.name === "My Actual Portfolio") &&
          actChartTraces.some((tr) => tr.name === "Net Invested Capital") &&
          actChartTraces.some((tr) => tr.name === "Cash-Flow-Matched S&P 500 (SPY)") &&
          actChartTraces.some((tr) => tr.name === "Cash-Flow-Matched Classic 60/40") &&
          doc.querySelectorAll("#actual-returns-metrics-tbody tr").length === 3;

        // Toggle scope (`all`) and timeframe (`ytd` -> `max`) and info popover
        doc.querySelector('[data-actual-returns-scope="all"]').click();
        await doc.flush();
        checks.actualReturnsScopeSwitchedToAll =
          doc.querySelector('[data-actual-returns-scope="all"]')?.getAttribute("aria-pressed") === "true";

        doc.querySelector('[data-actual-returns-range="ytd"]').click();
        await doc.flush();
        checks.actualReturnsYtdShowsPeriodBasis =
          (doc.getElementById("actual-returns-basis-badge")?.textContent || "").includes("Period return");

        const arInfoBtn = doc.querySelector('[popovertarget="actual-returns-info-popover"]');
        const arInfoPop = doc.getElementById("actual-returns-info-popover");
        arInfoBtn.click();
        const arOpen = Boolean(arInfoPop && arInfoPop.hasAttribute("data-popover-open"));
        arInfoBtn.click();
        const arClosed = Boolean(arInfoPop && !arInfoPop.hasAttribute("data-popover-open"));
        checks.actualReturnsInfoPopoverToggled = arOpen && arClosed;

        // Switch back to `Strategy Backtest`
        doc.querySelector('[data-portfolio-perf-view="backtest"]').click();
        await doc.flush();
        checks.switchedBackToStrategyBacktest =
          Boolean(doc.getElementById("portfolio-equity-chart"));

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    for k, passed in res["checks"].items():
        assert passed is True, f"Portfolios/QCD GUI check {k!r} failed: got {passed!r}"


def test_portfolio_and_app_bar_price_freshness_stale_vs_current(
    tmp_path: Path, live_gui_server: Tuple[str, Path]
):
    """
    Verifies `/#portfolios` (`#portfolio-price-freshness`) and App Bar (`#btn-app-freshness`
    + `#app-freshness-popover`) render `Prices through ...`, `Last updated: ...`, and
    amber `Stale` vs. green `Current` badges accurately without altering `#btn-app-freshness`
    button text (`"Data status"`).
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        const checks = {};

        // 1. Force stale state on hydrated payload and re-render Portfolios + App Bar
        await goTab(doc, "portfolios");
        await doc.flush();

        const staleFreshness = {
          latest_eod_date: "2026-11-11",
          expected_eod_date: "2026-11-23",
          trading_days_behind: 8,
          last_market_poll_at: "",
          requires_initial_eod_sync: false,
          is_unrefreshed_seed: true,
          is_stale: true,
          prices_through_label: "Prices through 2026-11-11 · 8 trading days behind",
          status_state: "stale",
          status_badge_label: "Stale · 8 trading days behind",
          status_detail: "Closing prices end on 2026-11-11 (8 trading days behind 2026-11-23).",
        };
        win.WC.state.payload.market_price_freshness = staleFreshness;
        win.WC.state.payload.widgets.portfolio_vs_alternatives.market_price_freshness = staleFreshness;
        win.WC.state.payload.widgets.sync_and_polling_status.market_price_freshness = staleFreshness;
        win.WC.state.payload.system_state.last_market_poll_at = "";
        // Set Today's +/- to null on stale quotes to verify muted "—" (never "$0 (+0.00%)")
        win.WC.state.payload.widgets.net_worth_buckets.today_change_dollars = null;
        win.WC.state.payload.widgets.net_worth_buckets.today_change_pct = null;
        for (const pObj of Object.values(win.WC.state.payload.widgets.net_worth_buckets.by_portfolio || {})) {
          pObj.today_change_dollars = null;
          pObj.today_change_pct = null;
        }
        for (const compRow of win.WC.state.payload.portfolios_comparison || []) {
          compRow.today_change_dollars = null;
          compRow.today_change_pct = null;
        }
        for (const posRow of win.WC.state.payload.widgets.net_worth_buckets.positions || []) {
          posRow.day_change_dollars = null;
          posRow.day_change_pct = null;
        }
        win.WC.renderAll();
        await doc.flush();

        const pBarStale = doc.getElementById("portfolio-price-freshness");
        const pThroughStale = doc.getElementById("portfolio-prices-through");
        const pUpdStale = doc.getElementById("portfolio-prices-updated");
        const pBadgeStale = doc.getElementById("portfolio-prices-status-badge");
        const appBtn = doc.getElementById("btn-app-freshness");
        const popThrough = doc.getElementById("freshness-prices-through");
        const popStatus = doc.getElementById("freshness-price-status");
        const headlineHtmlStale = doc.getElementById("portfolio-holdings-headline")?.innerHTML || "";

        checks.stalePortfolioBarRendered =
          Boolean(pBarStale) &&
          pBarStale.classList.contains("is-stale") &&
          pBarStale.getAttribute("data-freshness-state") === "stale" &&
          pThroughStale.textContent === "Prices through 2026-11-11 · 8 trading days behind" &&
          pUpdStale.textContent === "Last EOD sync: Not yet refreshed" &&
          pBadgeStale.classList.contains("badge-amber") &&
          pBadgeStale.textContent === "Stale · 8 trading days behind";

        checks.staleTodayDeltaRendersDashNotZero =
          headlineHtmlStale.includes("—") &&
          !headlineHtmlStale.includes("(0.00%)") &&
          !headlineHtmlStale.includes("(+0.00%)");

        checks.staleAppBarSynced =
          appBtn.textContent === "Data status" &&
          appBtn.classList.contains("is-stale") &&
          appBtn.getAttribute("data-freshness-state") === "stale" &&
          popThrough.textContent === "Prices through 2026-11-11 · 8 trading days behind" &&
          popStatus.classList.contains("badge-amber") &&
          popStatus.textContent.includes("Stale");

        // 2. Switch to up-to-date current state and verify green Current badge, local EOD sync time & EOD schedule label
        const currentFreshness = {
          latest_eod_date: "2026-11-23",
          expected_eod_date: "2026-11-23",
          trading_days_behind: 0,
          last_market_poll_at: "2026-11-23T21:25:00Z",
          last_market_poll_local: "2026-11-23 14:25 MST",
          eod_processed_today: true,
          eod_schedule_label: "Today's EOD signals processed (2026-11-23 close)",
          requires_initial_eod_sync: false,
          is_unrefreshed_seed: false,
          is_stale: false,
          prices_through_label: "Prices through 2026-11-23",
          status_state: "current",
          status_badge_label: "Current",
          status_detail: "Closing prices are current through 2026-11-23.",
        };
        win.WC.state.payload.market_price_freshness = currentFreshness;
        win.WC.state.payload.widgets.portfolio_vs_alternatives.market_price_freshness = currentFreshness;
        win.WC.state.payload.widgets.sync_and_polling_status.market_price_freshness = currentFreshness;
        win.WC.state.payload.system_state.last_market_poll_at = "2026-11-23T21:25:00Z";
        win.WC.renderAll();
        await doc.flush();

        const pBarCurr = doc.getElementById("portfolio-price-freshness");
        const pThroughCurr = doc.getElementById("portfolio-prices-through");
        const pUpdCurr = doc.getElementById("portfolio-prices-updated");
        const pSchedCurr = doc.getElementById("portfolio-eod-schedule");
        const pBadgeCurr = doc.getElementById("portfolio-prices-status-badge");
        const popMktAtCurr = doc.getElementById("freshness-market-at");
        const hlSchedCurr = doc.querySelector("#portfolio-trade-highlights [data-trade-highlights-eod-schedule]");

        checks.currentPortfolioBarRendered =
          Boolean(pBarCurr) &&
          !pBarCurr.classList.contains("is-stale") &&
          pBarCurr.getAttribute("data-freshness-state") === "current" &&
          pThroughCurr.textContent === "Prices through 2026-11-23" &&
          pUpdCurr.textContent === "Last EOD sync: 2026-11-23 14:25 MST" &&
          pSchedCurr?.textContent === "Today's EOD signals processed (2026-11-23 close)" &&
          Boolean(hlSchedCurr && hlSchedCurr.textContent.includes("Today's EOD signals processed (2026-11-23 close)")) &&
          popMktAtCurr?.textContent === "2026-11-23 14:25 MST" &&
          pBadgeCurr.classList.contains("badge-green") &&
          pBadgeCurr.textContent === "Current" &&
          doc.getElementById("portfolio-prices-detail") === null;

        checks.currentAppBarSynced =
          appBtn.textContent === "Data status" &&
          !appBtn.classList.contains("is-stale") &&
          appBtn.getAttribute("data-freshness-state") === "current" &&
          popThrough.textContent === "2026-11-23" &&
          popStatus.classList.contains("badge-green") &&
          popStatus.textContent === "Current";

        // 3. Verify #btn-seed-strategy-holdings filters out non-backtestable 401(k) CIT symbols
        const citPrimBucket = win.WC.state.payload.widgets.net_worth_buckets.by_portfolio.primary;
        const citPrimData = win.WC.state.payload.portfolios_data.primary;
        const origPrimPositions = citPrimBucket.positions;
        const origBacktestable = citPrimBucket.backtestable_tickers;
        const origDataPositions = citPrimData.positions;
        const origDataBacktestable = citPrimData.backtestable_tickers;
        const mockCitPositions = [
          { ticker: "CIT_GROWTH_401K", market_value: 50000, shares: 500, live_price: 100 },
          { ticker: "SPY", market_value: 30000, shares: 60, live_price: 500 },
          { ticker: "BND", market_value: 20000, shares: 250, live_price: 80 },
        ];
        citPrimBucket.positions = mockCitPositions;
        citPrimBucket.backtestable_tickers = ["BND", "SPY"];
        citPrimData.positions = mockCitPositions;
        citPrimData.backtestable_tickers = ["BND", "SPY"];
        win.WC.renderDashboardGrid();
        await doc.flush();
        doc.getElementById("btn-seed-strategy-holdings")?.click();
        await doc.flush();
        const seededSleeveTickers = Array.from(doc.querySelectorAll('[data-sleeve-field="ticker"]')).map(
          (el) => el.value
        );
        checks.seedHoldingsFilteredOutCit =
          JSON.stringify(seededSleeveTickers.slice().sort()) === JSON.stringify(["BND", "SPY"]) &&
          !seededSleeveTickers.includes("CIT_GROWTH_401K");
        citPrimBucket.positions = origPrimPositions;
        citPrimBucket.backtestable_tickers = origBacktestable;
        citPrimData.positions = origDataPositions;
        citPrimData.backtestable_tickers = origDataBacktestable;

        // 4. Verify cold-boot requires_initial_eod_sync setup cards on Portfolios & Projections + 1-click sync
        const savedFullPayload = JSON.parse(JSON.stringify(win.WC.state.payload));
        const coldFreshness = {
          latest_eod_date: null,
          expected_eod_date: "2026-11-23",
          trading_days_behind: 0,
          last_market_poll_at: "",
          requires_initial_eod_sync: true,
          is_unrefreshed_seed: false,
          is_stale: true,
          prices_through_label: "No closing prices stored yet",
          status_state: "stale",
          status_badge_label: "Initial price sync required",
          status_detail: "Connect to the internet and click Refresh once.",
        };
        win.WC.state.payload.market_price_freshness = coldFreshness;
        win.WC.state.payload.plan_assumptions = null;
        win.WC.state.payload.widgets.portfolio_vs_alternatives.requires_initial_eod_sync = true;
        win.WC.state.payload.widgets.lifecycle_telemetry.requires_initial_eod_sync = true;
        win.WC.state.payload.widgets.decumulation_tax_projection.requires_initial_eod_sync = true;
        win.WC.state.payload.widgets.monte_carlo_cones.requires_initial_eod_sync = true;
        win.WC.renderAll();
        await doc.flush();

        await goTab(doc, "portfolios");
        const portSyncCard = doc.getElementById("portfolios-initial-sync-card");
        checks.portfoliosColdBootSetupCardPreservesPositions =
          Boolean(portSyncCard) &&
          Boolean(portSyncCard.querySelector('[data-action="trigger-initial-eod-sync"]')) &&
          doc.getElementById("portfolio-equity-chart") === null &&
          (doc.getElementById("dashboard-grid")?.textContent || "").includes("Current Investment Positions");

        await goTab(doc, "settings");
        checks.settingsHandlesNullPlanAssumptionsCleanly =
          (doc.getElementById("settings-fixed-income-summary")?.textContent || "").includes(
            "Download closing market prices"
          );

        await goTab(doc, "projections");
        const projSyncCard = doc.getElementById("projections-initial-sync-card");
        checks.projectionsColdBootSetupCardPreservesCapex =
          Boolean(projSyncCard) &&
          Boolean(projSyncCard.querySelector('[data-action="trigger-initial-eod-sync"]')) &&
          doc.getElementById("decum-cone-chart") === null &&
          Boolean(doc.getElementById("capex-accordion"));

        let initialSyncPollTriggered = false;
        fetchHook = async (urlStr, opts) => {
          if (opts && opts.method === "POST" && String(urlStr).includes("/api/poll/trigger?poll_type=both")) {
            initialSyncPollTriggered = true;
          }
        };
        projSyncCard.querySelector('[data-action="trigger-initial-eod-sync"]').click();
        await doc.flush();
        fetchHook = null;
        checks.initialSyncButtonTriggeredPollAndHydrated =
          initialSyncPollTriggered === true &&
          doc.getElementById("projections-initial-sync-card") === null &&
          Boolean(doc.getElementById("decum-cone-chart"));
        void savedFullPayload;

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    for k, passed in res["checks"].items():
        assert passed is True, f"Price freshness GUI check {k!r} failed: got {passed!r}"


def test_intraday_partial_sparkline_svg_and_freshness_states(
    live_gui_server: str, tmp_path: Path
):
    """
    Verifies Market & Holdings Today partial-day SVG geometry and freshness badges across:
      1. Unrefreshed open session (`status_state = "prior_close"`): amber `Prior close` badge, visible
         `#freshness-prices-through` (`is-stale = false` on `#btn-app-freshness`), `"—"` delta, and
         full-width dashed `prev_close` baseline (`x1="2" x2="70"`) with 0 `<polyline>`/`<circle>`.
      2. Opening bell (`x_frac = [0.0]`): minimum `1.5px` horizontal segment (`x = 2.0..3.5`) + `<circle cx="3.5">`
         and green `Intraday · Live` badge.
      3. Mid-morning (`x_frac = [0.0, 0.25]`): proportional `x = 19.0` (`< 40`) endpoint `<circle>` and `<polygon>`
         fill while dashed `prev_close` `<line>` spans `x1="2"` to `x2="70"`.
      4. Session close (`x_frac = [0.0, 0.5, 1.0]`): full-session `<circle cx="70.0">`.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#portfolios");
        await goTab(doc, "portfolios");
        const checks = {};

        function setFreshnessAndStrip(freshnessObj, spyQuote) {
          win.WC.state.payload.market_price_freshness = freshnessObj;
          win.WC.state.payload.widgets.portfolio_vs_alternatives.market_price_freshness = freshnessObj;
          win.WC.state.payload.widgets.sync_and_polling_status.market_price_freshness = freshnessObj;
          win.WC.state.payload.market_strip = [spyQuote];
          win.WC.renderAll();
        }

        // 1. Unrefreshed open session (`prior_close`): dashed reference line only, no polyline/circle, amber badge, no is-stale dot
        setFreshnessAndStrip(
          {
            latest_eod_date: "2026-11-27",
            expected_eod_date: "2026-11-27",
            active_session_date: "2026-11-30",
            intraday_active: false,
            intraday_as_of_et: null,
            trading_days_behind: 0,
            is_unrefreshed_seed: false,
            requires_initial_eod_sync: false,
            is_stale: false,
            status_state: "prior_close",
            status_badge_label: "Prior close",
            prices_through_label: "Prior close · 2026-11-27",
            status_detail: "Showing prior settled close (2026-11-27) — click Refresh to download today's intraday quotes.",
          },
          {
            ticker: "SPY",
            name: "SPDR S&P 500 ETF Trust",
            is_yield_index: false,
            open_price: null,
            last_price: 600.0,
            prev_close: 600.0,
            change_dollars: null,
            change_pct: null,
            as_of_date: "2026-11-27",
            sparkline_closes: [],
            sparkline_x_fracs: [],
            sparkline_source: "none",
          }
        );
        await doc.flush();

        const appBtn = doc.getElementById("btn-app-freshness");
        const popThrough = doc.getElementById("freshness-prices-through");
        const popStatus = doc.getElementById("freshness-price-status");
        const pBadge = doc.getElementById("portfolio-prices-status-badge");
        const spyPriorCard = doc.querySelector('#portfolio-market-strip [data-market-ticker="SPY"]');
        const priorLine = spyPriorCard?.querySelector("svg line");
        checks.priorCloseRendersBaselineOnlyAndAmberNoStale =
          !appBtn.classList.contains("is-stale") &&
          popThrough.hidden === false &&
          popThrough.textContent === "Prior close · 2026-11-27" &&
          popStatus.classList.contains("badge-amber") &&
          popStatus.textContent === "Prior close" &&
          pBadge.classList.contains("badge-amber") &&
          pBadge.textContent === "Prior close" &&
          Boolean(priorLine) &&
          priorLine.getAttribute("x1") === "2" &&
          priorLine.getAttribute("x2") === "70" &&
          spyPriorCard.querySelector("svg polyline") === null &&
          spyPriorCard.querySelector("svg circle") === null &&
          (spyPriorCard.querySelector(".sparkline-card-delta")?.textContent || "").trim() === "—";

        // 2. Opening bell (09:30 ET, x_frac = [0.0]): minimum 1.5px opening segment x = 2.0..3.5 + circle at cx = 3.5
        const liveFresh = {
          latest_eod_date: "2026-11-27",
          expected_eod_date: "2026-11-27",
          active_session_date: "2026-11-30",
          intraday_active: true,
          intraday_as_of_et: "09:31",
          trading_days_behind: 0,
          is_unrefreshed_seed: false,
          requires_initial_eod_sync: false,
          is_stale: false,
          status_state: "current",
          status_badge_label: "Intraday · Live",
          prices_through_label: "Intraday quotes · 2026-11-30 09:31 ET · EOD through 2026-11-27",
          status_detail: "Showing intraday session quotes for 2026-11-30 (09:31 ET); strategy signals use settled closes through 2026-11-27.",
        };
        setFreshnessAndStrip(liveFresh, {
          ticker: "SPY",
          name: "SPDR S&P 500 ETF Trust",
          is_yield_index: false,
          open_price: 602.5,
          last_price: 602.5,
          prev_close: 600.0,
          change_dollars: 2.5,
          change_pct: (2.5 / 600.0) * 100.0,
          as_of_date: "2026-11-30",
          sparkline_closes: [602.5],
          sparkline_x_fracs: [0.0],
          sparkline_source: "intraday_open_last",
        });
        await doc.flush();

        const spyBellCard = doc.querySelector('#portfolio-market-strip [data-market-ticker="SPY"]');
        const bellBadge = doc.getElementById("portfolio-prices-status-badge");
        const bellPolyPts = spyBellCard?.querySelector("svg polyline")?.getAttribute("points") || "";
        const bellCoords = bellPolyPts
          .trim()
          .split(/\s+/)
          .map((pair) => pair.split(",").map(Number));
        const bellCircleCx = Number(spyBellCard?.querySelector("svg circle")?.getAttribute("cx"));
        checks.openingBellRendersMinimumSegmentAndLiveBadge =
          !appBtn.classList.contains("is-stale") &&
          popThrough.hidden === false &&
          popThrough.textContent.includes("Intraday quotes · 2026-11-30 09:31 ET") &&
          bellBadge.classList.contains("badge-green") &&
          bellBadge.textContent === "Intraday · Live" &&
          bellCoords.length === 2 &&
          Math.abs(bellCoords[0][0] - 2.0) < 0.05 &&
          Math.abs(bellCoords[1][0] - 3.5) < 0.05 &&
          Math.abs(bellCircleCx - 3.5) < 0.05;

        // 3. Mid-morning (x_frac = [0.0, 0.25] -> x = 2 + 0.25 * 68 = 19.0 < 40)
        setFreshnessAndStrip(liveFresh, {
          ticker: "SPY",
          name: "SPDR S&P 500 ETF Trust",
          is_yield_index: false,
          open_price: 601.0,
          last_price: 604.0,
          prev_close: 600.0,
          change_dollars: 4.0,
          change_pct: (4.0 / 600.0) * 100.0,
          as_of_date: "2026-11-30",
          sparkline_closes: [601.0, 604.0],
          sparkline_x_fracs: [0.0, 0.25],
          sparkline_source: "intraday_5m",
        });
        await doc.flush();

        const spyMidCard = doc.querySelector('#portfolio-market-strip [data-market-ticker="SPY"]');
        const midLine = spyMidCard?.querySelector("svg line");
        const midCircleCx = Number(spyMidCard?.querySelector("svg circle")?.getAttribute("cx"));
        const midPolyPts = spyMidCard?.querySelector("svg polygon")?.getAttribute("points") || "";
        const midPolyXs = midPolyPts
          .trim()
          .split(/\s+/)
          .map((pair) => Number(pair.split(",")[0]));
        checks.midMorningPartialCurveStopsAt19WhileBaselineSpans70 =
          midLine.getAttribute("x1") === "2" &&
          midLine.getAttribute("x2") === "70" &&
          Math.abs(midCircleCx - 19.0) < 0.1 &&
          midCircleCx < 40 &&
          Math.max(...midPolyXs) <= 19.1;

        // 4. Session close (x_frac = [0.0, 0.5, 1.0] -> cx = 70.0)
        setFreshnessAndStrip(liveFresh, {
          ticker: "SPY",
          name: "SPDR S&P 500 ETF Trust",
          is_yield_index: false,
          open_price: 601.0,
          last_price: 605.0,
          prev_close: 600.0,
          change_dollars: 5.0,
          change_pct: (5.0 / 600.0) * 100.0,
          as_of_date: "2026-11-30",
          sparkline_closes: [601.0, 603.0, 605.0],
          sparkline_x_fracs: [0.0, 0.5, 1.0],
          sparkline_source: "intraday_5m",
        });
        await doc.flush();

        const endCircleCx = Number(
          doc.querySelector('#portfolio-market-strip [data-market-ticker="SPY"] svg circle')?.getAttribute("cx")
        );
        checks.sessionCloseReaches70 = Math.abs(endCircleCx - 70.0) < 0.05;

        // 5. Item 5: Account-group popover, 1-portfolio hides #portfolio-comparison-section, 2+ portfolios renders per-row Edit
        const grpInfoBtn = doc.getElementById("btn-portfolio-groups-info");
        const grpPop = doc.getElementById("portfolio-groups-popover");
        let groupsPopoverOk = false;
        if (grpInfoBtn && grpPop) {
          grpInfoBtn.click();
          const opened = grpPop.hasAttribute("data-popover-open");
          grpInfoBtn.click();
          const closed = !grpPop.hasAttribute("data-popover-open");
          groupsPopoverOk =
            opened &&
            closed &&
            (grpPop.textContent || "").includes("Account Groups") &&
            (grpPop.textContent || "").includes("Saved Strategies");
        }
        checks.groupsPopoverOk = groupsPopoverOk;

        const origComp = win.WC.state.payload.portfolios_comparison.slice();
        win.WC.state.payload.portfolios_comparison = [origComp[0]];
        win.WC.portfolios.rerenderPortfoliosTab();
        await doc.flush();
        checks.singlePortfolioHidesComparisonTable =
          doc.getElementById("portfolio-comparison-section") === null;

        win.WC.state.payload.portfolios_comparison = origComp;
        win.WC.portfolios.rerenderPortfoliosTab();
        await doc.flush();
        const editBtns = doc.querySelectorAll("#portfolio-comparison-section [data-edit-portfolio-id]");
        checks.multiPortfolioShowsComparisonAndRowEdit =
          origComp.length >= 2 && editBtns.length === origComp.length;

        const secPid = String(origComp[1]?.id || "");
        doc.querySelector(`#portfolio-comparison-section [data-edit-portfolio-id="${secPid}"]`)?.click();
        await doc.flush();
        checks.rowEditOpenedTargetPortfolioDialog =
          doc.getElementById("portfolio-manage-dialog")?.open === true &&
          doc.getElementById("portfolio-manage-id")?.value === secPid;
        doc.getElementById("btn-cancel-portfolio-manage")?.click();
        await doc.flush();

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    for k, ok in res["checks"].items():
        assert ok is True, f"Partial sparkline / freshness GUI check {k!r} failed: got {ok!r}"


