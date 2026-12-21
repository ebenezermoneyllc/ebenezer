/**
 * Ebenezer Money Portfolios Tab Coordinator (`tab_portfolios.js`)
 *
 * Thin `< 600`-line orchestrator delegating state, Market & Holdings Today, Tracked
 * Portfolios comparison, Strategy Backtest / My Actual Returns charts, Allocation
 * Drift, Strategy Trade History, and Strategy Builder / Dialogs to `WC.portfolios`
 * submodules (`portfolios/port_*.js`).
 *
 * Zero raw hex or hardcoded rgba literals; zero financial math in JavaScript.
 */

(function () {
  "use strict";

  const WC = window.WC;
  const P = WC?.portfolios;
  if (!WC || !P) {
    throw new Error("portfolios submodules must load before tab_portfolios.js");
  }

  const S = P.state;
  const { escapeHtml } = WC.fmt;
  const { openAppDialog, showNotice, runUiAsync, renderWidgetCard } = WC.ui;

  function renderGrid(gridEl, state) {
    const trackedList = P.getTrackedPortfoliosList(state);
    const activePid = P.resolveActivePortfolioId(state);
    const activeData = P.getActivePortfolioData(state);
    const activeMeta = trackedList.find((p) => String(p.id) === activePid) || {};
    const activeName = String(activeData.name || activeMeta.name || "Primary Portfolio");
    const isPrimary = Boolean(activeMeta.is_primary) || activePid === "primary";

    P.syncDraftSleevesFromState(false);

    const portfolioOptionsHtml =
      trackedList.length > 0
        ? trackedList
            .map(
              (p) =>
                `<option value="${escapeHtml(p.id)}" ${
                  String(p.id) === activePid ? "selected" : ""
                }>${escapeHtml(p.name || p.id)}${p.is_primary ? " (Primary)" : ""}</option>`
            )
            .join("")
        : `<option value="primary" selected>Primary Portfolio (Primary)</option>`;

    const headerHtml = `
      <div class="chart-controls-inline">
        <label for="portfolio-active-select" class="field-hint">Account group:</label>
        <button
          type="button"
          class="info-popover-btn"
          id="btn-portfolio-groups-info"
          popovertarget="portfolio-groups-popover"
          aria-label="How Account groups and Saved strategies differ"
        >ⓘ</button>
        <div
          id="portfolio-groups-popover"
          popover="auto"
          class="eb-popover"
          aria-label="Account groups vs saved strategies explanation"
        >
          <strong>Account Groups (Tracked Portfolios) vs. Saved Strategies</strong>
          <p style="margin:0.35rem 0 0;">
            <strong>Account Groups (Tracked Portfolios):</strong> Every household starts with <strong>Primary Portfolio</strong> (<code>Primary</code>), which groups all investment accounts by default and supplies your <strong>Target Portfolio Strategy</strong> to <strong>Projections</strong>. Click <strong>Edit</strong> to rename a portfolio or choose which investment accounts it includes, or click <strong>+ New portfolio</strong> to split specific accounts (such as a taxable bridge brokerage) into a second account group with its own target strategy.
          </p>
          <p style="margin:0.35rem 0 0;">
            <strong>Saved Strategies:</strong> Custom sleeve recipes are loaded and saved in <strong>Edit Target Portfolio Strategy &amp; Trend Rules</strong> at the bottom of this tab.
          </p>
        </div>
        <select id="portfolio-active-select" class="inline-control" aria-label="Active tracked portfolio">
          ${portfolioOptionsHtml}
        </select>
        <button type="button" class="btn btn-sm" id="btn-portfolio-new">+ New portfolio</button>
        <button type="button" class="btn btn-sm" id="btn-portfolio-rename">Edit</button>
        <button type="button" class="btn btn-sm" id="btn-portfolio-delete" ${
          isPrimary ? "disabled hidden" : ""
        }>Delete</button>
      </div>
    `;

    const requiresInitialSync = Boolean(
      state?.market_price_freshness?.requires_initial_eod_sync ||
        state?.widgets?.portfolio_vs_alternatives?.requires_initial_eod_sync ||
        activeData?.requires_initial_eod_sync
    );

    const bodyHtml = [
      P.renderMarketAndHoldingsSectionHtml(
        state,
        activeData,
        trackedList,
        requiresInitialSync
      ),
      P.renderMultiPortfolioComparisonHtml(trackedList, activePid),
      P.renderPerformanceSectionHtml(
        state,
        activeData,
        activeName,
        requiresInitialSync
      ),
      P.renderPositionsSectionHtml(
        state,
        activePid,
        activeData,
        activeMeta,
        activeName
      ),
      P.renderDriftSectionHtml(state, activeData, activeName),
      P.renderTradeHistoryAccordionHtml(activePid, activeData, activeName),
      P.renderStrategyAccordionHtml(state, activeData, activeName),
    ].join("");

    gridEl.innerHTML = renderWidgetCard({
      widgetId: "portfolio_vs_alternatives",
      title: "Portfolios & Strategy",
      isWide: true,
      headerHtml,
      bodyHtml,
    });
    if (S.TRADE_HISTORY_ACCORDION_OPEN && !S.TRADE_HISTORY_DATA && !S.TRADE_HISTORY_LOADING) {
      void P.ensurePortfolioTradeHistoryLoaded(activePid);
    }
  }

  // Intentional simplification (<1% impact): uncommitted sleeve drafts (S.IS_STRATEGY_DIRTY) persist across tab switches without an unsaved-draft dot on #app-tab-portfolios ($0.00 math impact).
  function applyDraftSleeveFieldEdit(targetEl) {
    const sleeveField = targetEl.getAttribute("data-sleeve-field");
    if (!sleeveField) return false;
    const idx = Number(targetEl.getAttribute("data-sleeve-idx"));
    if (S.DRAFT_PORTFOLIO_SLEEVES[idx]) {
      S.IS_STRATEGY_DIRTY = true;
      S.STRATEGY_ACCORDION_OPEN = true;
      S.STRATEGY_STATUS_MSG = "";
      S.STRATEGY_ERROR_MSG = "";
      if (sleeveField === "ticker") {
        const nextSym = String(targetEl.value || "").trim().toUpperCase();
        S.DRAFT_PORTFOLIO_SLEEVES[idx].ticker = nextSym;
        const isReserve = nextSym === "CASH" || nextSym === "BIL";
        const rowEl = targetEl.closest("tr");
        const ruleSel = rowEl ? rowEl.querySelector('select[data-sleeve-field="trend_rule"]') : null;
        const reserveHint = rowEl ? rowEl.querySelector(`[data-sleeve-reserve-hint="${idx}"]`) : null;
        if (isReserve) {
          S.DRAFT_PORTFOLIO_SLEEVES[idx].trend_rule = "none";
          if (ruleSel) {
            ruleSel.value = "none";
            ruleSel.disabled = true;
          }
        } else if (ruleSel) {
          ruleSel.disabled = false;
        }
        if (reserveHint) {
          reserveHint.hidden = !isReserve;
        }
      } else if (sleeveField === "target_weight_pct") {
        S.DRAFT_PORTFOLIO_SLEEVES[idx].target_weight_pct = Number(targetEl.value || 0);
      } else if (sleeveField === "trend_rule") {
        const curSym = String(S.DRAFT_PORTFOLIO_SLEEVES[idx].ticker || "").trim().toUpperCase();
        S.DRAFT_PORTFOLIO_SLEEVES[idx].trend_rule =
          curSym === "CASH" || curSym === "BIL" ? "none" : targetEl.value;
      }
      P.updateStrategyWeightTotalBadgeDom();
      P.reconcileSelectedStrategyOptionAfterDraftEdit();
    }
    return true;
  }

  function init() {
    P.registerAndBindPortfolioDialogs();

    if (S.LISTENERS_BOUND) return;
    S.LISTENERS_BOUND = true;

    const grid = document.getElementById("dashboard-grid");
    if (!grid) return;

    grid.addEventListener(
      "toggle",
      (e) => {
        if (WC.state.activeTab !== "portfolios" || !e.target) return;
        if (e.target.id === "portfolio-strategy-accordion") {
          S.STRATEGY_ACCORDION_OPEN = Boolean(e.target.open);
        } else if (e.target.id === "portfolio-trade-history-accordion") {
          S.TRADE_HISTORY_ACCORDION_OPEN = Boolean(e.target.open);
          if (S.TRADE_HISTORY_ACCORDION_OPEN) {
            return P.ensurePortfolioTradeHistoryLoaded(
              P.resolveActivePortfolioId(WC.state.payload)
            );
          }
        }
      },
      true
    );

    grid.addEventListener("input", (e) => {
      if (WC.state.activeTab !== "portfolios" || !e.target) return;
      applyDraftSleeveFieldEdit(e.target);
    });

    grid.addEventListener(
      "change",
      runUiAsync(async (e) => {
        if (WC.state.activeTab !== "portfolios" || !e.target) return;

        if (e.target.id === "portfolio-active-select") {
          P.selectTrackedPortfolio(e.target.value);
          return;
        }
        if (e.target.id === "portfolio-trade-history-sleeve-filter") {
          S.TRADE_HISTORY_SLEEVE_FILTER = String(e.target.value || "all");
          P.updateTradeHistoryBodyDom();
          return;
        }
        if (e.target.id === "portfolio-trade-history-kind-filter") {
          S.TRADE_HISTORY_KIND_FILTER = String(e.target.value || "all");
          P.updateTradeHistoryBodyDom();
          return;
        }
        if (applyDraftSleeveFieldEdit(e.target)) return;

        const action = e.target.getAttribute("data-action");
        if (action === "filter-portfolio-positions") {
          S.PORTFOLIO_POSITIONS_ACCOUNT_FILTER = e.target.value;
          P.rerenderPortfoliosTab();
        } else if (action === "select-strategy-template-or-saved") {
          P.handleStrategySelectChange(e.target.value);
        }
      })
    );

    grid.addEventListener(
      "click",
      runUiAsync(async (e) => {
        if (WC.state.activeTab !== "portfolios" || WC.state.busyDepth > 0) return;

        const editCompBtn = e.target.closest("[data-edit-portfolio-id]");
        if (editCompBtn) {
          P.openRenamePortfolioDialog(editCompBtn.getAttribute("data-edit-portfolio-id"));
          return;
        }

        const selCompBtn = e.target.closest("[data-select-portfolio-id]");
        if (selCompBtn) {
          const targetPid = String(
            selCompBtn.getAttribute("data-select-portfolio-id") || ""
          ).trim();
          const curPid = P.resolveActivePortfolioId(WC.state.payload);
          if (targetPid && targetPid === curPid) {
            P.openRenamePortfolioDialog(targetPid);
          } else {
            P.selectTrackedPortfolio(targetPid);
          }
          return;
        }

        if (e.target.closest("#btn-export-positions-csv")) {
          await P.exportPositionsCsv();
          return;
        }

        if (e.target.closest("#btn-portfolio-new")) {
          P.openNewPortfolioDialog();
          return;
        }

        if (e.target.closest("#btn-portfolio-rename")) {
          P.openRenamePortfolioDialog();
          return;
        }

        if (e.target.closest("#btn-portfolio-delete")) {
          await P.deleteActiveTrackedPortfolio();
          return;
        }

        const perfViewBtn = e.target.closest("[data-portfolio-perf-view]");
        if (perfViewBtn) {
          S.PORTFOLIO_PERF_VIEW =
            perfViewBtn.getAttribute("data-portfolio-perf-view") === "actual"
              ? "actual"
              : "backtest";
          P.rerenderPortfoliosTab();
          return;
        }

        const actualScopeBtn = e.target.closest("[data-actual-returns-scope]");
        if (actualScopeBtn) {
          S.ACTUAL_RETURNS_SCOPE =
            actualScopeBtn.getAttribute("data-actual-returns-scope") === "all"
              ? "all"
              : "portfolio";
          P.rerenderPortfoliosTab();
          return;
        }

        const actualRangeBtn = e.target.closest("[data-actual-returns-range]");
        if (actualRangeBtn) {
          S.ACTUAL_RETURNS_RANGE =
            actualRangeBtn.getAttribute("data-actual-returns-range") || "max";
          P.rerenderPortfoliosTab();
          return;
        }

        const driftViewBtn = e.target.closest("[data-drift-view]");
        if (driftViewBtn) {
          S.DRIFT_TABLE_VIEW =
            driftViewBtn.getAttribute("data-drift-view") === "tax_buckets"
              ? "tax_buckets"
              : "summary";
          P.rerenderPortfoliosTab();
          return;
        }

        const rangeBtn = e.target.closest("[data-portfolio-range]");
        if (rangeBtn) {
          const nextRange = rangeBtn.getAttribute("data-portfolio-range") || "max";
          S.ACTIVE_TIMEFRAME = nextRange;
          S.CUSTOM_ZOOM_WINDOW = null;
          P.refreshActiveToolbarPillsDom();
          const pid = P.resolveActivePortfolioId(WC.state.payload);
          const activeData = P.getActivePortfolioData(WC.state.payload);
          const endIso = activeData?.sample_basis_badge?.end_date || WC.fmt.todayIsoLocal();
          const win = P.computeRangeWindowDates(nextRange, endIso);
          await P.fetchBacktestWindow(pid, win.start, win.end);
          return;
        }

        const scaleBtn = e.target.closest("[data-portfolio-scale]");
        if (scaleBtn) {
          S.PORTFOLIO_CHART_SCALE =
            scaleBtn.getAttribute("data-portfolio-scale") === "linear" ? "linear" : "log";
          P.refreshActiveToolbarPillsDom();
          P.mountCharts(WC.state.payload);
          return;
        }

        if (e.target.closest("#btn-portfolio-reset-zoom")) {
          S.ACTIVE_TIMEFRAME = "max";
          S.CUSTOM_ZOOM_WINDOW = null;
          S.BACKTEST_WINDOW_DATA = null;
          P.refreshActiveToolbarPillsDom();
          const pid = P.resolveActivePortfolioId(WC.state.payload);
          await P.fetchBacktestWindow(pid, null, null);
          return;
        }

        if (e.target.closest("[data-delete-saved-strategy]")) {
          await P.deleteSelectedSavedStrategy();
          return;
        }

        if (e.target.closest("[data-seed-strategy-holdings]")) {
          P.seedSleevesFromCurrentHoldings();
          return;
        }

        if (e.target.closest("[data-add-strategy-sleeve]")) {
          S.DRAFT_PORTFOLIO_SLEEVES.push({
            ticker: "",
            target_weight_pct: 10,
            trend_rule: "none",
          });
          S.IS_STRATEGY_DIRTY = true;
          S.STRATEGY_ACCORDION_OPEN = true;
          S.STRATEGY_STATUS_MSG = "";
          S.STRATEGY_ERROR_MSG = "";
          P.reconcileSelectedStrategyOptionAfterDraftEdit();
          P.rerenderPortfoliosTab();
          return;
        }

        const remBtn = e.target.closest("[data-remove-sleeve-idx]");
        if (remBtn) {
          const idx = Number(remBtn.getAttribute("data-remove-sleeve-idx"));
          if (S.DRAFT_PORTFOLIO_SLEEVES.length > 1 && S.DRAFT_PORTFOLIO_SLEEVES[idx]) {
            S.DRAFT_PORTFOLIO_SLEEVES.splice(idx, 1);
            S.IS_STRATEGY_DIRTY = true;
            S.STRATEGY_ACCORDION_OPEN = true;
            S.STRATEGY_STATUS_MSG = "";
            S.STRATEGY_ERROR_MSG = "";
            P.reconcileSelectedStrategyOptionAfterDraftEdit();
            P.rerenderPortfoliosTab();
          }
          return;
        }

        if (e.target.closest("[data-open-save-strategy]")) {
          const check = P.validateAndNormalizeDraftStrategySleeves();
          if (check.error) {
            S.STRATEGY_ACCORDION_OPEN = true;
            S.STRATEGY_STATUS_MSG = "";
            S.STRATEGY_ERROR_MSG = check.error;
            P.rerenderPortfoliosTab();
            showNotice(check.error, true);
            return;
          }
          S.STRATEGY_ERROR_MSG = "";
          openAppDialog("save-strategy-dialog");
          return;
        }

        if (e.target.closest("[data-save-portfolio-strategy]")) {
          await P.saveActivePortfolioStrategy();
        }
      })
    );
  }

  P.renderGrid = renderGrid;
  P.init = init;

  WC.registerTab("portfolios", {
    init,
    renderGrid,
    mountCharts: P.mountCharts,
    onStateUpdated: P.onStateUpdated,
    onProfileSynced: P.onProfileSynced,
  });
})();
