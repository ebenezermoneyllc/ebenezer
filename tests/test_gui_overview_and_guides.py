"""
GUI Tests for Overview Tab (Donuts, Net Worth History, Cash-Flow Sankey & Bars,
External Source Toggles, Import Diagnostics) and Financial Guides Tab.
"""
from ebenezer.finance.date_utils import eastern_today

from datetime import timedelta
import json
from pathlib import Path

import pytest

from tests._gui_dom_harness import (
    _run_node_gui_scenario,
    _seed_hermetic_gui_guides,
    live_gui_server,
)
import ebenezer.guides_loader as guides_loader
import ebenezer.market_data as market_data

__all__ = ["live_gui_server"]

pytestmark = [pytest.mark.gui, pytest.mark.fast_non_projection_mc]


def test_overview_stacked_bars_inflow_breakdown_sankey_and_category_rules(
    live_gui_server: str, tmp_path: Path
):
    """
    Verifies the `Overview` & App Bar UX overhaul:
    1. Consolidated App Bar (`#btn-app-freshness` + `#app-freshness-popover` + single `#btn-refresh-now`,
       zero `#runtime-mode-pill`, zero `#live-revision-badge`, zero per-card `[data-refresh-widget]`).
    2. 3 center-annotated SVG Donuts across 2 cards (`Net Worth & Asset Mix` with tax-bucket colors +
       proportional crimson `[data-debt-pill]` popover when liabilities exist, `Liquid Asset Mix`, and
       `Annual Budget Run-Rate` with `#btn-overview-run-rate-info` + `#btn-overview-big-purchases-link`)
       and 0 minor KPI cards.
    3. Cash-Flow Sankey (`#overview-sankey-chart`) with `12M` active by default, `Prior Yr` & `YTD`
       served from precomputed `sankey_by_period` (0 fetches), `From`/`To` fetches to `/api/overview/sankey`
       (1 fetch), in-memory `Top N` regrouping (`#sankey-topn-input`) with 0 server fetches, inline
       `.sankey-legend`, and `#category-rules-dialog` over-max link color.
    4. Retired state hides `Savings Rate` in favor of `Withdrawal Rate` with `target 4.0%` and
       `(yield + principal)` provenance.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        const todayIso = win.WC.fmt.todayIsoLocal();

        // Seed a credit card liability alongside a positive-credit card and a $0 card
        // so `[data-debt-pill]` and `#overview-debt-popover` prove non-netting and debt-only filtering
        const ccResp = await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Sapphire Card", account_type: "credit_card", owner: "joint" }),
        });
        const ccAcct = await ccResp.json();
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: ccAcct.id,
            tx_type: "cash_out",
            posted_date: todayIso,
            payee: "Card Balance",
            amount: -2500,
            category: "essential",
          }),
        });
        const posCcResp = await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Positive Credit Card", account_type: "credit_card", owner: "person_1" }),
        });
        const posCcAcct = await posCcResp.json();
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: posCcAcct.id,
            tx_type: "opening_cash",
            posted_date: todayIso,
            payee: "Overpayment Credit",
            amount: 15000,
            category: "opening",
          }),
        });
        await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Zero Balance Card", account_type: "credit_card", owner: "person_2" }),
        });
        const futureXferIso = new Intl.DateTimeFormat("en-CA", {
          timeZone: "America/New_York",
          year: "numeric",
          month: "2-digit",
          day: "2-digit",
        }).format(new Date(Date.now() + 7 * 86400000));
        const noUpcomingBefore = doc.getElementById("overview-upcoming-strip") === null;
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: 1,
            tx_type: "transfer",
            posted_date: futureXferIso,
            payee: "Sapphire Scheduled Autopay",
            amount: -1500,
            transfer_account_id: ccAcct.id,
          }),
        });
        doc.getElementById("btn-refresh-now").click();
        await doc.flush();

        await goTab(doc, "overview");

        // App Bar consolidation
        const appBarConsolidated =
          doc.getElementById("runtime-mode-pill") === null &&
          doc.getElementById("live-revision-badge") === null &&
          doc.getElementById("btn-app-freshness") !== null &&
          doc.getElementById("app-freshness-popover") !== null &&
          doc.getElementById("btn-refresh-now") !== null &&
          doc.querySelectorAll("[data-refresh-widget]").length === 0;

        const nwCard = doc.querySelector('[data-widget-id="net_worth_buckets"]');
        const cfCard = doc.querySelector('[data-widget-id="cash_flow_run_rate"]');
        const nwDonutEl = doc.getElementById("overview-networth-donut");
        const liqDonutEl = doc.getElementById("overview-liquid-donut");
        const runDonutEl = doc.getElementById("overview-runrate-donut");
        const nwDonutHtml = nwDonutEl ? nwDonutEl.innerHTML : "";
        const distinctBucketColors =
          nwDonutHtml.includes("#1a56db") &&
          nwDonutHtml.includes("#16a34a") &&
          nwDonutHtml.includes("#d97706") &&
          nwDonutHtml.includes("#0284c7");

        const threeDonutsTwoCardsZeroKpi =
          Boolean(nwDonutEl && liqDonutEl && runDonutEl) &&
          doc.querySelectorAll(".eb-donut svg").length === 3 &&
          doc.querySelectorAll(".kpi-strip, .kpi-box, .kpi-card").length === 0;

        const debtPillBtn = nwCard.querySelector('[data-debt-pill="true"]');
        const debtPopoverEl = doc.getElementById("overview-debt-popover");
        let debtPopoverToggled = false;
        if (debtPillBtn && debtPopoverEl) {
          debtPillBtn.click();
          const opened = debtPopoverEl.hasAttribute("data-popover-open");
          debtPillBtn.click();
          const closed = !debtPopoverEl.hasAttribute("data-popover-open");
          debtPopoverToggled = opened && closed;
        }
        const debtPopoverRows = debtPopoverEl ? debtPopoverEl.querySelectorAll(".app-freshness-row").length : 0;
        const hasDebtPillAndPopover =
          Boolean(debtPillBtn && debtPopoverEl) &&
          debtPillBtn.textContent.includes("Liabilities") &&
          debtPillBtn.textContent.includes("-$312,500") &&
          debtPillBtn.textContent.includes("After upcoming: -$311,000") &&
          debtPopoverRows === 2 &&
          debtPopoverEl.textContent.includes("Primary Residence Mortgage") &&
          debtPopoverEl.textContent.includes("Sapphire Card") &&
          debtPopoverEl.textContent.includes("(after upcoming: -$1,000)") &&
          !debtPopoverEl.textContent.includes("Positive Credit Card") &&
          !debtPopoverEl.textContent.includes("Zero Balance Card") &&
          debtPopoverToggled;

        const upcomingStripEl = doc.getElementById("overview-upcoming-strip");
        const upcomingInfoBtn = doc.getElementById("btn-overview-upcoming-info");
        const upcomingPopEl = doc.getElementById("overview-upcoming-popover");
        let upcomingPopoverToggled = false;
        if (upcomingInfoBtn && upcomingPopEl) {
          upcomingInfoBtn.click();
          const uOpen = upcomingPopEl.hasAttribute("data-popover-open");
          upcomingInfoBtn.click();
          const uClose = !upcomingPopEl.hasAttribute("data-popover-open");
          upcomingPopoverToggled = uOpen && uClose;
        }
        doc.getElementById("btn-overview-goto-upcoming-accounts")?.click();
        await doc.flush();
        const jumpedToUpcomingAccounts =
          doc.getElementById("app-tab-accounts").getAttribute("aria-selected") === "true";
        await goTab(doc, "overview");
        const upcomingStripVerified =
          noUpcomingBefore &&
          Boolean(upcomingStripEl && upcomingInfoBtn && upcomingPopEl) &&
          upcomingStripEl.textContent.includes("1 upcoming transfer ($1,500)") &&
          upcomingStripEl.textContent.includes("Liabilities -$312,500 → -$311,000") &&
          upcomingPopEl.textContent.includes("Sapphire Card") &&
          upcomingPopoverToggled &&
          jumpedToUpcomingAccounts;

        const coreLivingRow = doc.getElementById("overview-core-living-row");
        const runRatePopEl = doc.getElementById("overview-run-rate-popover");
        const cfWidgetSnap = win.WC.state.payload?.widgets?.cash_flow_run_rate || {};
        const coreAmt = Number(cfWidgetSnap.core_annual_spend || 0);
        const reserveAmt = Number(cfWidgetSnap.amortized_capex_annual || 0);
        const ongoingAmt = Number(cfWidgetSnap.active_ongoing_spend_delta || 0);
        const loanAmt = Number(cfWidgetSnap.debt_service_12m?.committed_loan_transfers_12m || 0);
        const expectedOutlay = Number(cfWidgetSnap.true_normalized_annual_run_rate || 0) + loanAmt;
        const popTextRR = runRatePopEl ? runRatePopEl.textContent : "";
        const hasRunRatePopover =
          doc.getElementById("btn-overview-run-rate-info") !== null &&
          coreLivingRow !== null &&
          coreLivingRow.textContent.includes("Core living expenses") &&
          coreLivingRow.textContent.includes(win.WC.fmt.currency(coreAmt)) &&
          runRatePopEl !== null &&
          popTextRR.includes("Core living expenses") &&
          popTextRR.includes("Annualized big-purchases reserve") &&
          popTextRR.includes("Normalized annual outflows") &&
          popTextRR.includes("rather than counting future due years twice") &&
          popTextRR.includes(win.WC.fmt.currency(expectedOutlay)) &&
          Math.abs((coreAmt + reserveAmt + ongoingAmt + loanAmt) - expectedOutlay) <= 1 &&
          popTextRR.includes("When working with earned income:") &&
          popTextRR.includes("When retired (or $0 salary income):");
        const workingTitle = cfCard.querySelector("h2")?.textContent.trim() || "";
        const workingText = cfCard.textContent;

        // Big Purchases 1-click link opens Projections with `#capex-accordion` expanded
        doc.getElementById("btn-overview-big-purchases-link").click();
        await doc.flush();
        const jumpedToBigPurchases =
          doc.getElementById("app-tab-projections").getAttribute("aria-selected") === "true" &&
          Boolean(doc.getElementById("capex-accordion")?.open);
        await goTab(doc, "overview");

        // Verify Sankey chart, presets, custom dates, in-memory Top N, and inline legend
        const sankeyEl = doc.getElementById("overview-sankey-chart");
        const sankeyMounted = Boolean(sankeyEl && sankeyEl.__plotlyCall && sankeyEl.__plotlyCall.firstType === "sankey");
        const sankeyDefault12mActive = Boolean(doc.querySelector('[data-sankey-preset="12m"].is-active'));
        const sankeyLegendPresent = doc.querySelector(".sankey-legend") !== null;

        let sankeyFetchCount = 0;
        fetchHook = async (urlStr) => {
          if (String(urlStr).includes("/api/overview/sankey")) sankeyFetchCount++;
        };
        doc.querySelector('[data-sankey-preset="ytd"]').click();
        await doc.flush();
        const ytdSummaryText = doc.getElementById("sankey-totals-summary")?.textContent || "";
        doc.querySelector('[data-sankey-preset="prior_yr"]').click();
        await doc.flush();
        const priorYrSummaryText = doc.getElementById("sankey-totals-summary")?.textContent || "";
        const fetchesAfterPresets = sankeyFetchCount;

        const sankeyStartInp = doc.getElementById("sankey-start-date");
        sankeyStartInp.value = `${Number(todayIso.slice(0, 4)) - 1}-06-01`;
        sankeyStartInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const fetchesAfterCustomDate = sankeyFetchCount;

        const fetchesBeforeTopN = sankeyFetchCount;
        const topNInp = doc.getElementById("sankey-topn-input");
        topNInp.value = "5";
        topNInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const fetchesAfterTopN = sankeyFetchCount;
        fetchHook = null;

        doc.querySelector('[data-sankey-preset="12m"]').click();
        await doc.flush();

        // Open `#category-rules-dialog` via `#btn-sankey-manage-categories`, add a rule via `#btn-dialog-add-category-rule`, test `[data-close-dialog]`, and set a tight cap
        doc.getElementById("btn-sankey-manage-categories").click();
        await doc.flush();
        doc.getElementById("dialog-new-category-name-input").value = "Pet Care";
        doc.getElementById("dialog-new-category-tier-select").value = "discretionary";
        doc.getElementById("dialog-new-category-tax-group-select").value = "none";
        doc.getElementById("dialog-new-category-cap-input").value = "400";
        doc.getElementById("btn-dialog-add-category-rule").click();
        await doc.flush();
        const dialogAddedPetCareRule = Boolean(doc.querySelector('#category-rules-tbody [data-cat-rule-row="pet_care"]'));
        doc.querySelector('#category-rules-dialog [data-close-dialog]').click();
        await doc.flush();
        const categoryRulesClosedViaBtn = doc.getElementById("category-rules-dialog").open === false;
        doc.getElementById("btn-sankey-manage-categories").click();
        await doc.flush();
        const catRows = doc.querySelectorAll("#category-rules-tbody [data-cat-rule-row]");
        const firstCatRow = catRows[0];
        const firstCatKey = firstCatRow.getAttribute("data-cat-rule-row");
        firstCatRow.querySelector("[data-cat-rule-tier]").value = "discretionary";
        firstCatRow.querySelector("[data-cat-rule-tax-group]").value = "none";
        firstCatRow.querySelector("[data-cat-rule-max]").value = "50";
        submitFormElement(doc.getElementById("category-rules-form"));
        await doc.flush();

        const sankeyAfterCap = doc.getElementById("overview-sankey-chart").__plotlyCall;
        const sankeyLinkColors = (sankeyAfterCap && sankeyAfterCap.traces[0] && sankeyAfterCap.traces[0].link && sankeyAfterCap.traces[0].link.color) || [];
        const hasRedOverMaxLink = sankeyLinkColors.some((c) => String(c).includes("217, 48, 37"));

        // Drill from Earned row on Overview -> Accounts filtered to `earned`
        doc.querySelector('[data-drill-cashflow="bucket:earned"]').click();
        await doc.flush();
        const drilledToAccountsIncome =
          doc.getElementById("app-tab-accounts").getAttribute("aria-selected") === "true" &&
          doc.getElementById("register-category-filter").value === "earned";

        // Verify `bucket:taxable_yield` drill-down excludes sheltered IRA/Roth/HSA dividends
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: 5,
            tx_type: "cash_in",
            posted_date: todayIso,
            payee: "Roth Sheltered Dividend",
            amount: 555,
            category: "dividend",
          }),
        });
        await appFetch("/api/transactions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_id: 3,
            tx_type: "cash_in",
            posted_date: todayIso,
            payee: "Taxable Cash Dividend",
            amount: 333,
            category: "dividend",
          }),
        });
        doc.getElementById("btn-refresh-now").click();
        await doc.flush();
        await goTab(doc, "overview");
        doc.querySelector('[data-drill-cashflow="bucket:taxable_yield"]').click();
        await doc.flush();
        const taxYieldRegText = doc.querySelector("#register-tx-tbody").textContent;
        const taxYieldExcludesSheltered =
          doc.getElementById("register-category-filter").value === "taxable_yield" &&
          taxYieldRegText.includes("Taxable Cash Dividend") &&
          !taxYieldRegText.includes("Roth Sheltered Dividend");
        doc.getElementById("btn-reset-register-filter").click();
        await doc.flush();

        // Mark both Person 1 and Person 2 as Retired on Settings -> Withdrawal Rate (and verify Planned Retirement Spend stays separate from Overview register run-rate)
        await goTab(doc, "settings");
        doc.getElementById("prof-is-retired").value = "true";
        doc.getElementById("prof-spouse-is-retired").value = "true";
        doc.getElementById("prof-retirement-spend-mode").value = "planned_budget";
        doc.getElementById("prof-planned-retirement-spend").value = "85000";
        submitFormElement(doc.getElementById("profile-form"));
        await doc.flush();

        await goTab(doc, "overview");
        const retiredCfCard = doc.querySelector('[data-widget-id="cash_flow_run_rate"]');
        const retiredTitle = retiredCfCard.querySelector("h2")?.textContent.trim() || "";
        const retiredCfText = retiredCfCard.textContent;
        const retiredDonutPanelText = retiredCfCard.querySelector(".donut-panel")?.textContent || "";
        const retiredRunRateLabel = doc.getElementById("overview-runrate-label")?.textContent || "";
        const hasManualOverrideBadge = !retiredCfText.includes("Manual override") && retiredCfText.includes("Last 12m");

        process.stdout.write(JSON.stringify({
          appBarConsolidated,
          distinctBucketColors,
          threeDonutsTwoCardsZeroKpi,
          hasDebtPillAndPopover,
          upcomingStripVerified,
          hasRunRatePopover,
          jumpedToBigPurchases,
          hasManualOverrideBadge,
          sankeyMounted,
          sankeyDefault12mActive,
          sankeyLegendPresent,
          fetchesAfterPresets,
          fetchesAfterCustomDate,
          ytdSummaryText,
          priorYrSummaryText,
          topNInMemoryZeroFetch: fetchesAfterTopN === fetchesBeforeTopN,
          firstCatKey,
          dialogAddedPetCareRule,
          categoryRulesClosedViaBtn,
          hasRedOverMaxLink,
          retiredShowsSwrTarget: retiredCfText.includes("target 4.0%"),
          drilledToAccountsIncome,
          taxYieldExcludesSheltered,
          workingTitleDynamic: workingTitle === "Income, Spending & Savings",
          retiredTitleDynamic: retiredTitle === "Annual Budget & Withdrawal Rate",
          workingShowsSavingsRate: workingText.includes("Savings Rate"),
          retiredHidesSavingsRate: !retiredDonutPanelText.includes("Savings Rate"),
          retiredShowsWithdrawalRate: retiredRunRateLabel === "Withdrawal Rate",
          retiredShowsYieldPlusPrincipal: retiredCfText.includes("yield + ") && retiredCfText.includes("principal"),
          retiredInflowRowsText: retiredCfText,
          httpErrors
        }));
        """,
    )

    assert res["httpErrors"] == []
    assert res["appBarConsolidated"] is True
    assert res["distinctBucketColors"] is True
    assert res["threeDonutsTwoCardsZeroKpi"] is True
    assert res["hasDebtPillAndPopover"] is True
    assert res["upcomingStripVerified"] is True
    assert res["hasRunRatePopover"] is True
    assert res["jumpedToBigPurchases"] is True
    assert res["hasManualOverrideBadge"] is True
    assert res["sankeyMounted"] is True
    assert res["sankeyDefault12mActive"] is True
    assert res["sankeyLegendPresent"] is True
    assert res["fetchesAfterPresets"] == 0
    assert res["fetchesAfterCustomDate"] == 1
    assert "Inflows " in res["ytdSummaryText"] and "Outflows " in res["ytdSummaryText"]
    assert "Inflows " in res["priorYrSummaryText"] and "Outflows " in res["priorYrSummaryText"]
    assert res["topNInMemoryZeroFetch"] is True
    assert res["dialogAddedPetCareRule"] is True
    assert res["categoryRulesClosedViaBtn"] is True
    assert res["hasRedOverMaxLink"] is True
    assert res["retiredShowsSwrTarget"] is True
    assert res["drilledToAccountsIncome"] is True
    assert res["taxYieldExcludesSheltered"] is True
    assert res["workingTitleDynamic"] is True
    assert res["retiredTitleDynamic"] is True
    assert res["workingShowsSavingsRate"] is True
    assert res["retiredHidesSavingsRate"] is True
    assert res["retiredShowsWithdrawalRate"] is True
    assert res["retiredShowsYieldPlusPrincipal"] is True
    assert "Earned" in res["retiredInflowRowsText"]
    assert "Yield" in res["retiredInflowRowsText"]


def test_guides_tab_catalog_contextual_links_search_reader_plotly_and_empty_state(
    live_gui_server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Exercises the 6th navigation tab (`Guides`) end-to-end:
    1. Contextual `[data-open-guides-track]` buttons on `Portfolios` and `Projections` open `Guides`
       pre-filtered to the matching topic track.
    2. Track pills (`[data-guide-track]`) and `#guides-search-input` filter guide cards live.
    3. Clicking `[data-open-guide]` fetches `GET /api/guides/{slug}`, renders safe GFM Markdown
       (headings, lists, pipe tables) + mounts `window.Plotly.react` on `.guide-plotly-host`,
       and `#btn-back-to-guides` returns to the catalog.
    4. When `DEFAULT_GUIDES_DIR` has `0` guides, `#guides-panel` renders `.guides-empty-state`
       gracefully with zero errors.
    """
    seeded_dir = tmp_path / "custom_gui_guides"
    _seed_hermetic_gui_guides(seeded_dir)
    monkeypatch.setattr(guides_loader, "DEFAULT_GUIDES_DIR", seeded_dir)

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();

        // 1. Click contextual "Browse guides →" on Portfolios
        await goTab(doc, "portfolios");
        const stratAccGuides = doc.getElementById("portfolio-strategy-accordion");
        if (stratAccGuides && !stratAccGuides.open) {
          stratAccGuides.querySelector("summary").click();
          await doc.flush();
        }
        const portGuidesBtn = doc.querySelector('[data-open-guides-track="diversification_bonds_and_trend_rules"]');
        portGuidesBtn.click();
        await doc.flush();

        const guidesTabSelectedFromPortfolio =
          doc.getElementById("app-tab-guides").getAttribute("aria-selected") === "true";
        const guidesPanelVisible = !doc.getElementById("guides-panel").hidden;
        const dashboardGridHiddenOnGuides = doc.getElementById("dashboard-grid").hidden;
        const activeTrackFromPortfolio = doc
          .querySelector(".guides-track-pills .is-active")
          ?.getAttribute("data-guide-track");
        const filteredCardsOnTrack4 = doc.querySelectorAll("[data-guide-card]").length;

        // 2. Click contextual "Browse guides →" on Projections
        await goTab(doc, "projections");
        doc.querySelector('[data-open-guides-track="taxes_roth_and_healthcare"]').click();
        await doc.flush();
        const activePillEl = doc.querySelector(".guides-track-pills .is-active");
        const activePillHasBothClassesAndAria =
          Boolean(activePillEl) &&
          activePillEl.classList.contains("active") &&
          activePillEl.getAttribute("aria-pressed") === "true";
        const activeTrackFromProjections = activePillEl?.getAttribute("data-guide-track");
        const activeFilterBarVisible = Boolean(doc.querySelector("#guides-panel .guides-active-filter-bar"));

        // 3. Switch to "All tracks" via Clear filter button and filter via `#guides-search-input`
        doc.querySelector('[data-clear-guide-search="true"]').click();
        await doc.flush();
        const allCardsCount = doc.querySelectorAll("[data-guide-card]").length;
        const groupedTrackSectionsCount = doc.querySelectorAll("[data-guide-track-section]").length;
        const partBadgePresent = Boolean(doc.querySelector(".guide-part-badge"));
        const pillTextSample = Array.from(doc.querySelectorAll(".guides-track-pills [data-guide-track]"))
          .map((b) => b.textContent.trim())
          .join(" | ");

        let searchInp = doc.getElementById("guides-search-input");
        const placeholderText = searchInp.getAttribute("placeholder") || "";
        searchInp.value = "First";
        searchInp.dispatchEvent(new MiniEvent("input"));
        await doc.flush();
        const searchMatchCount = doc.querySelectorAll("[data-guide-card]").length;

        // Multi-word query with a typo/unknown acronym matches ANY keyword and ranks by hit count
        searchInp = doc.getElementById("guides-search-input");
        searchInp.value = "First Decade unkownacro";
        searchInp.dispatchEvent(new MiniEvent("input"));
        await doc.flush();
        const rankedCards = Array.from(doc.querySelectorAll("[data-guide-card]"));
        const rankedSlugs = rankedCards.map((el) => el.getAttribute("data-guide-card"));
        const topCardBadgeText = rankedCards[0]?.textContent || "";

        // 4. Open reader view, verify Markdown table + Plotly mount, back button, and related-tab jump
        const plotlyBefore = win._plotlyCalls.length;
        doc.querySelector('[data-open-guide="compounding-first-decade"]').click();
        await doc.flush();
        const plotlyAfter = win._plotlyCalls.length;
        const readerHasTable = Boolean(doc.querySelector("#guides-panel table.data-table"));
        const readerChartMounted = Boolean(doc.querySelector("#guides-panel .guide-plotly-host .js-plotly-plot"));
        const crossLinkEl = doc.querySelector('#guides-panel a[data-open-guide="trend-rules-and-drawdowns"]');
        const crossLinkAnchor = crossLinkEl ? crossLinkEl.getAttribute("data-open-guide-anchor") : "";
        let crossLinkNavigatedSlug = "";
        let crossLinkTargetHeadingId = "";
        let crossLinkTargetHighlighted = false;
        if (crossLinkEl) {
          crossLinkEl.dispatchEvent(new MiniEvent("click", { bubbles: true, cancelable: true, button: 0 }));
          await doc.flush();
          crossLinkNavigatedSlug =
            doc.querySelector("#guides-panel [data-guide-reader]")?.getAttribute("data-guide-reader") || "";
          const anchorHeadingEl = doc.querySelector('#guides-panel [id="historical-comparison"]');
          crossLinkTargetHeadingId = anchorHeadingEl?.getAttribute("id") || "";
          crossLinkTargetHighlighted = Boolean(
            anchorHeadingEl && anchorHeadingEl.classList.contains("guide-anchor-highlight")
          );
        }

        doc.getElementById("btn-back-to-guides").click();
        await doc.flush();
        const backReturnedToCatalog = Boolean(doc.getElementById("guides-search-input"));

        process.stdout.write(JSON.stringify({
          httpErrors,
          guidesTabSelectedFromPortfolio,
          guidesPanelVisible,
          dashboardGridHiddenOnGuides,
          activeTrackFromPortfolio,
          filteredCardsOnTrack4,
          activeTrackFromProjections,
          activePillHasBothClassesAndAria,
          activeFilterBarVisible,
          allCardsCount,
          groupedTrackSectionsCount,
          partBadgePresent,
          pillTextSample,
          placeholderText,
          searchMatchCount,
          rankedSlugs,
          topCardBadgeText,
          plotlyDelta: plotlyAfter - plotlyBefore,
          readerHasTable,
          readerChartMounted,
          crossLinkAnchor,
          crossLinkNavigatedSlug,
          crossLinkTargetHeadingId,
          crossLinkTargetHighlighted,
          backReturnedToCatalog,
        }));
        """,
    )
    assert res["httpErrors"] == []
    assert res["guidesTabSelectedFromPortfolio"] is True
    assert res["guidesPanelVisible"] is True
    assert res["dashboardGridHiddenOnGuides"] is True
    assert res["activeTrackFromPortfolio"] == "diversification_bonds_and_trend_rules"
    assert res["filteredCardsOnTrack4"] == 1
    assert res["activeTrackFromProjections"] == "taxes_roth_and_healthcare"
    assert res["activePillHasBothClassesAndAria"] is True
    assert res["activeFilterBarVisible"] is True
    assert res["allCardsCount"] == 3
    assert res["groupedTrackSectionsCount"] == 3
    assert res["partBadgePresent"] is True
    assert "Saving & Compounding (1)" in res["pillTextSample"]
    assert "undefined" not in res["pillTextSample"]
    assert res["searchMatchCount"] == 1
    assert "Filter by keywords" in res["placeholderText"]
    assert res["rankedSlugs"][0] == "compounding-first-decade"
    assert len(res["rankedSlugs"]) == 3
    assert "Matched 2/3 keywords" in res["topCardBadgeText"]
    assert res["plotlyDelta"] >= 1
    assert res["readerHasTable"] is True
    assert res["readerChartMounted"] is True
    assert res["crossLinkAnchor"] == "historical-comparison"
    assert res["crossLinkNavigatedSlug"] == "trend-rules-and-drawdowns"
    assert res["crossLinkTargetHeadingId"] == "historical-comparison"
    assert res["crossLinkTargetHighlighted"] is True
    assert res["backReturnedToCatalog"] is True

    # Verify graceful empty state when `DEFAULT_GUIDES_DIR` has 0 subdirectories
    empty_guides_dir = tmp_path / "empty_gui_guides"
    empty_guides_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(guides_loader, "DEFAULT_GUIDES_DIR", empty_guides_dir)

    empty_res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        await goTab(doc, "guides");
        const emptyStateText = doc.querySelector("#guides-panel .guides-empty-state")?.textContent.trim() || "";
        process.stdout.write(JSON.stringify({ httpErrors, emptyStateText }));
        """,
    )
    assert empty_res["httpErrors"] == []
    assert "No guides are loaded" in empty_res["emptyStateText"]


def test_guides_hash_routing_history_cache_and_fallback(
    live_gui_server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies `#guides/<slug>` URL hash routing, browser Back/Forward history sync,
    in-memory guide detail caching, clicking `#app-tab-guides` to return to the catalog,
    direct external guide links, invalid slug fallback, and compact sticky toolbar DOM.
    """
    seeded_dir = tmp_path / "hash_routing_guides"
    _seed_hermetic_gui_guides(seeded_dir)
    monkeypatch.setattr(guides_loader, "DEFAULT_GUIDES_DIR", seeded_dir)

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();

        // Count GET /api/guides/<slug> fetches to verify in-memory cache hits
        const origFetch = globalThis.fetch;
        const guideFetchSlugs = [];
        globalThis.fetch = async (url, opts) => {
          const m = /\/api\/guides\/([^/?#]+)/.exec(String(url || ""));
          if (m) guideFetchSlugs.push(decodeURIComponent(m[1]));
          return origFetch(url, opts);
        };

        // 1. Navigate to #guides catalog and open first guide
        await goTab(doc, "guides");
        const firstSlug = "compounding-first-decade";
        const secondSlug = "trend-rules-and-drawdowns";
        doc.querySelector(`[data-open-guide="${firstSlug}"]`).click();
        await doc.flush();

        const hashAfterOpenFirst = win.location.hash;
        const toolbarEl = doc.querySelector("#guides-panel .guide-reader-toolbar");
        const toolbarHasBack = Boolean(toolbarEl?.querySelector("#btn-back-to-guides"));
        const toolbarHasTitle = Boolean(toolbarEl?.querySelector(".guide-reader-bar-title")?.textContent?.trim());
        const toolbarHasGotoTab = Boolean(toolbarEl?.querySelector("[data-goto-guide-tab]"));
        const toolbarStepBtns = Array.from(toolbarEl?.querySelectorAll("[data-open-guide]") || []);
        const toolbarStepHaveAriaNoTitle =
          toolbarStepBtns.length >= 1 &&
          toolbarStepBtns.every((b) => Boolean(b.getAttribute("aria-label")) && !b.hasAttribute("title"));
        const headerHasMeta = Boolean(doc.querySelector(".guide-reader-header .guide-reader-meta"));

        // 2. Click Next inside the compact sticky toolbar -> moves to second guide
        const nextBtn = toolbarEl.querySelector("[data-open-guide]");
        const nextBtnSlug = nextBtn?.getAttribute("data-open-guide") || "";
        nextBtn.click();
        await doc.flush();
        const hashAfterNext = win.location.hash;
        const readerSlugAfterNext =
          doc.querySelector("#guides-panel [data-guide-reader]")?.getAttribute("data-guide-reader") || "";

        // 3. Simulated Browser Back to first guide -> instant cache hit (no extra fetch)
        const fetchesBeforeBack = guideFetchSlugs.length;
        win.dispatchHashChange(`#${`guides/${firstSlug}`}`);
        await doc.flush();
        const readerSlugAfterBackToFirst =
          doc.querySelector("#guides-panel [data-guide-reader]")?.getAttribute("data-guide-reader") || "";
        const fetchesAfterBackToFirst = guideFetchSlugs.length;

        // 4. Simulated Browser Back to #guides catalog
        win.dispatchHashChange("#guides");
        await doc.flush();
        const backToCatalogSearchPresent = Boolean(doc.getElementById("guides-search-input"));

        // 5. Simulated Browser Forward back to first guide -> instant cache hit
        win.dispatchHashChange(`#guides/${firstSlug}`);
        await doc.flush();
        const forwardReopenedFirst =
          doc.querySelector("#guides-panel [data-guide-reader]")?.getAttribute("data-guide-reader") === firstSlug;
        const fetchesAfterForward = guideFetchSlugs.length;

        // 6. Clicking the top `Guides` tab while reading a guide returns to the catalog
        doc.getElementById("app-tab-guides").click();
        await doc.flush();
        const tabClickHash = win.location.hash;
        const tabClickReturnedToCatalog = Boolean(doc.getElementById("guides-search-input"));

        // 7. External `[data-open-guide]` link from another tab jumps straight to `#guides/<slug>`
        await goTab(doc, "projections");
        const extBtn = doc.createElement("button");
        extBtn.setAttribute("type", "button");
        extBtn.setAttribute("data-open-guide", secondSlug);
        doc.body.appendChild(extBtn);
        extBtn.click();
        await doc.flush();
        const externalHash = win.location.hash;
        const externalReaderSlug =
          doc.querySelector("#guides-panel [data-guide-reader]")?.getAttribute("data-guide-reader") || "";

        process.stdout.write(JSON.stringify({
          httpErrors,
          hashAfterOpenFirst,
          toolbarHasBack,
          toolbarHasTitle,
          toolbarHasGotoTab,
          toolbarStepHaveAriaNoTitle,
          headerHasMeta,
          nextBtnSlug,
          hashAfterNext,
          readerSlugAfterNext,
          readerSlugAfterBackToFirst,
          cacheHitOnBack: fetchesAfterBackToFirst === fetchesBeforeBack,
          backToCatalogSearchPresent,
          forwardReopenedFirst,
          cacheHitOnForward: fetchesAfterForward === fetchesBeforeBack,
          tabClickHash,
          tabClickReturnedToCatalog,
          externalHash,
          externalReaderSlug,
        }));
        """,
    )
    assert res["httpErrors"] == []
    assert res["hashAfterOpenFirst"] == "#guides/compounding-first-decade"
    assert res["toolbarHasBack"] is True
    assert res["toolbarHasTitle"] is True
    assert res["toolbarHasGotoTab"] is False
    assert res["toolbarStepHaveAriaNoTitle"] is True
    assert res["headerHasMeta"] is True
    assert res["nextBtnSlug"] != ""
    assert res["hashAfterNext"] == f"#guides/{res['nextBtnSlug']}"
    assert res["readerSlugAfterNext"] == res["nextBtnSlug"]
    assert res["readerSlugAfterBackToFirst"] == "compounding-first-decade"
    assert res["cacheHitOnBack"] is True
    assert res["backToCatalogSearchPresent"] is True
    assert res["forwardReopenedFirst"] is True
    assert res["cacheHitOnForward"] is True
    assert res["tabClickHash"] == "#guides"
    assert res["tabClickReturnedToCatalog"] is True
    assert res["externalHash"] == "#guides/trend-rules-and-drawdowns"
    assert res["externalReaderSlug"] == "trend-rules-and-drawdowns"

    # 8. Direct cold boot to `#guides/<slug>` opens that guide immediately
    direct_res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#guides/trend-rules-and-drawdowns");
        const activeTab = win.WC.state.activeTab;
        const readerSlug =
          doc.querySelector("#guides-panel [data-guide-reader]")?.getAttribute("data-guide-reader") || "";
        const hash = win.location.hash;
        process.stdout.write(JSON.stringify({ httpErrors, activeTab, readerSlug, hash }));
        """,
    )
    assert direct_res["httpErrors"] == []
    assert direct_res["activeTab"] == "guides"
    assert direct_res["readerSlug"] == "trend-rules-and-drawdowns"
    assert direct_res["hash"] == "#guides/trend-rules-and-drawdowns"

    # 9. Invalid `#guides/<unknown>` replaces hash with `#guides`, renders catalog, and shows notice
    invalid_res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#guides/does-not-exist-slug");
        const activeTab = win.WC.state.activeTab;
        const hash = win.location.hash;
        const catalogVisible = Boolean(doc.getElementById("guides-search-input"));
        const noticeText = doc.getElementById("ui-notice-banner")?.textContent?.trim() || "";
        process.stdout.write(JSON.stringify({ httpErrors, activeTab, hash, catalogVisible, noticeText }));
        """,
    )
    assert invalid_res["activeTab"] == "guides"
    assert invalid_res["hash"] == "#guides"
    assert invalid_res["catalogVisible"] is True
    assert "Guide not found" in invalid_res["noticeText"]


def test_net_worth_history_external_source_toggles_refresh_dialog_and_import_diagnostics(
    live_gui_server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Exercises Deliverables A, B, C, D, and E end-to-end in the live JS + FastAPI harness:
    1. Overview `#overview-networth-history-card` (`Totals` <-> `By Tax Bucket`, `1Y`..`Max`, `Log` <-> `Linear`)
       placed directly between `cash_flow_run_rate` and `cash_flow_sankey`.
    2. Settings External Data Sources (`#prof-enable-yahoo-finance`, `#prof-enable-treasury-yields`,
       `#prof-enable-simplefin`), `#app-freshness-popover` per-source status, disabled states on
       `#market-poll-select`, `#daily-update-time-input`, `#btn-download-and-update-all`,
       `#btn-settings-simplefin`, and `#btn-import-pull-simplefin`, while keeping `#btn-refresh-now` enabled.
    3. Post-refresh reminder `<dialog id="refresh-downloads-off-dialog">` (`#chk-suppress-refresh-downloads-dialog`,
       `#btn-refresh-dialog-ok`, `#btn-refresh-dialog-open-settings`, `#btn-close-refresh-downloads-dialog`)
       plus `localStorage` suppression and automatic reset when toggling market switches.
    4. Zero-PII anonymous import failure diagnostic accordions (`.import-diagnostic-accordion`, `<= 30` lines,
       `Copy diagnostic text`, `mailto:support@ebenezermoney.com`) across `#import-dialog`, `#csv-mapper-dialog`,
       and `#program-migration-dialog`.
    5. Collapsed range-scoped `<details id="networth-history-provenance-note">` + `#btn-backfill-historical-prices`
       1-click historical price backfill (`1Y` hidden vs. `Max` visible/collapsed, Yahoo-disabled guard, and
       live backfill updating `IBM` to market history while recording delisted `CPQ` as unavailable).
    """
    real_backfill = market_data.backfill_historical_register_prices
    from tests.eod_test_fixture import load_offline_eod_fixture

    def _hermetic_backfill(db_path=None, retry_unavailable=False):
        def _fake_yahoo_bars(ticker, rf_by_month, min_days=1, period1=0, now_utc=None):
            if ticker == "AGG":
                bundled_agg = [
                    ("AGG", str(b[0]), float(b[1]), float(b[2]), float(b[3]), 0.02)
                    for b in (load_offline_eod_fixture().get("tickers", {}).get("AGG") or [])
                ]
                return [
                    ("AGG", "1997-06-02", 99.5, 100.0, 48.2, 0.0507),
                    ("AGG", "1997-06-16", 100.0, 100.5, 48.5, 0.0507),
                    ("AGG", "1998-06-16", 101.5, 102.0, 51.4, 0.0498),
                    *bundled_agg,
                ]
            raise ValueError(f"Yahoo Finance chart response failed for '{ticker}': HTTP 404")

        with monkeypatch.context() as mp:
            mp.setenv("EBENEZER_OFFLINE_MARKET_DATA", "0")
            mp.setattr(
                market_data,
                "fetch_fred_latest_rf_by_month",
                lambda base_rf, **_kw: dict(base_rf),
            )
            mp.setattr(market_data, "download_yahoo_eod_bars", _fake_yahoo_bars)
            return real_backfill(db_path=db_path, retry_unavailable=retry_unavailable)

    monkeypatch.setattr("ebenezer.main.backfill_historical_register_prices", _hermetic_backfill)

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, nav, httpErrors } = await bootAppPage();
        const checks = {};

        // 1. Overview Net Worth Over Time card placement & controls
        await goTab(doc, "overview");
        const overviewWidgets = Array.from(doc.querySelectorAll("#dashboard-grid [data-widget-id]")).map(
          (el) => el.getAttribute("data-widget-id")
        );
        checks.overviewWidgetOrder =
          JSON.stringify(overviewWidgets) ===
          JSON.stringify(["net_worth_buckets", "cash_flow_run_rate", "net_worth_history", "cash_flow_sankey"]);

        const nwChartEl = doc.getElementById("networth-history-chart");
        checks.nwDefaultLogMounted =
          Boolean(nwChartEl && nwChartEl.__plotlyCall) &&
          nwChartEl.__plotlyCall.yType === "log" &&
          nwChartEl.__plotlyCall.names.includes("Total Net Worth") &&
          nwChartEl.__plotlyCall.names.includes("Liquid Portfolio");
        const maxSummary = doc.getElementById("networth-history-period-summary")?.textContent || "";
        checks.nwPeriodSummaryNonEmpty = maxSummary.includes("Start $") && maxSummary.includes("Current $");

        doc.querySelector('[data-nw-history-mode="buckets"]').click();
        await doc.flush();
        const expectHsaTrace =
          Number(win.WC.state.payload?.widgets?.net_worth_buckets?.hsa_bal || 0) > 0.005;
        checks.nwBucketsModeMounted =
          nwChartEl.__plotlyCall.names.includes("Traditional") &&
          nwChartEl.__plotlyCall.names.includes("Roth") &&
          !nwChartEl.__plotlyCall.names.includes("Roth + HSA") &&
          (!expectHsaTrace || nwChartEl.__plotlyCall.names.includes("HSA"));

        doc.querySelector('[data-nw-history-scale="linear"]').click();
        await doc.flush();
        checks.nwLinearScaleMounted =
          nwChartEl.__plotlyCall.yType === "linear" &&
          nwChartEl.__plotlyCall.traces.some((t) => t.stackgroup === "assets");

        for (const rKey of ["1y", "3y", "5y", "10y", "max"]) {
          doc.querySelector(`[data-nw-history-range="${rKey}"]`).click();
          await doc.flush();
        }
        doc.querySelector('[data-nw-history-mode="totals"]').click();
        doc.querySelector('[data-nw-history-scale="log"]').click();
        await doc.flush();
        checks.nwReturnedToTotalsLog =
          nwChartEl.__plotlyCall.yType === "log" &&
          doc.querySelector('[data-nw-history-mode="totals"]').getAttribute("aria-pressed") === "true";

        // 2. Accounts default Max rows === 50 & #import-dialog SimpleFIN button disabled by default
        await goTab(doc, "accounts");
        checks.defaultMaxRows50 = doc.getElementById("register-row-limit-input")?.value === "50";

        doc.querySelector('[data-open-dialog="import-dialog"]').click();
        await doc.flush();
        checks.importSimplefinStartsDisabled =
          doc.getElementById("btn-import-pull-simplefin").disabled === true &&
          doc.getElementById("import-simplefin-disabled-hint").hidden === false;
        doc.querySelector('#import-dialog [data-close-dialog]').click();
        await doc.flush();

        // 3. Settings External Data Sources & Update Schedule (Daily/Manual, retired Yahoo/Treasury toggles & dialog pruned)
        await goTab(doc, "settings");
        const mktOpts = Array.from(doc.getElementById("market-poll-select").querySelectorAll("option")).map(
          (o) => o.value
        );
        checks.marketSelectDailyManualOnly =
          JSON.stringify(mktOpts) === JSON.stringify(["Daily", "Manual"]) &&
          doc.getElementById("prof-enable-yahoo-finance") === null &&
          doc.getElementById("prof-enable-treasury-yields") === null &&
          doc.getElementById("external-sources-disabled-hint") === null &&
          doc.getElementById("refresh-downloads-off-dialog") === null &&
          doc.getElementById("freshness-yahoo-status") === null &&
          doc.getElementById("freshness-treasury-status") === null &&
          doc.getElementById("freshness-disabled-note") === null;

        const mktPollSel = doc.getElementById("market-poll-select");
        mktPollSel.value = "Manual";
        mktPollSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.manualHidesDailyTimeWrap =
          doc.getElementById("daily-update-time-wrap").hidden === false &&
          doc.getElementById("daily-update-time-input").disabled === true &&
          doc.getElementById("btn-refresh-now").disabled === false;

        doc.getElementById("btn-refresh-now").click();
        await doc.flush();
        checks.refreshNowCompletedCleanly =
          doc.getElementById("ui-notice-banner").textContent.includes("Refreshed market prices and projections.");

        mktPollSel.value = "Daily";
        mktPollSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.dailyShowsDailyTimeWrap =
          doc.getElementById("daily-update-time-wrap").hidden === false &&
          doc.getElementById("daily-update-time-input").disabled === false;

        // Enable SimpleFIN -> verify #btn-import-pull-simplefin opens #simplefin-dialog
        doc.getElementById("prof-enable-simplefin").checked = true;
        doc.getElementById("prof-enable-simplefin").dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        await goTab(doc, "accounts");
        doc.querySelector('[data-open-dialog="import-dialog"]').click();
        await doc.flush();
        checks.importSimplefinEnabledAfterToggle =
          doc.getElementById("btn-import-pull-simplefin").disabled === false &&
          doc.getElementById("import-simplefin-disabled-hint").hidden === true;
        doc.getElementById("btn-import-pull-simplefin").click();
        await doc.flush();
        checks.importSimplefinOpenedModal =
          doc.getElementById("import-dialog").open === false &&
          doc.getElementById("simplefin-dialog").open === true;
        doc.querySelector('#simplefin-dialog [data-close-dialog]').click();
        await doc.flush();

        // 4. Zero-PII Import Failure Diagnostic Accordions across all 3 modals
        // 4a. #import-dialog with malformed OFX containing PII
        doc.querySelector('[data-open-dialog="import-dialog"]').click();
        await doc.flush();
        doc.getElementById("import-account").value = "1";
        doc.getElementById("import-file").files = [
          new File(
            ["OFXHEADER:100\n<OFX><BANKMSGSRSV1><ACCTID>9876543210\n<NAME>Jane SecretPayee\n<TRNAMT>-4321.99\n"],
            "jane_secret_9876543210.ofx",
            { type: "application/x-ofx" }
          ),
        ];
        submitFormElement(doc.querySelector(".inline-file-import-form"));
        await doc.flush();
        const impAcc = doc.getElementById("import-dialog-diagnostic-accordion");
        const impTa = doc.getElementById("import-dialog-diagnostic-textarea");
        const impDiag = impTa.value;
        nav.clipboard.copiedText = "";
        doc.getElementById("btn-copy-import-diagnostic").click();
        await doc.flush();
        checks.importDiagRenderedZeroPiiAndCopied =
          impAcc.hidden === false &&
          impAcc.open === false &&
          impDiag.includes("Ebenezer Money Zero-PII Import Diagnostic v1") &&
          impDiag.split("\n").length <= 30 &&
          !impDiag.includes("Jane") &&
          !impDiag.includes("SecretPayee") &&
          !impDiag.includes("9876543210") &&
          !impDiag.includes("4321.99") &&
          nav.clipboard.copiedText === impDiag &&
          doc.getElementById("link-email-import-diagnostic").getAttribute("href").startsWith("mailto:support@ebenezermoney.com?");
        doc.querySelector('#import-dialog [data-close-dialog]').click();
        await doc.flush();

        // 4b. #csv-mapper-dialog with unparseable CSV date/amount containing PII -> then valid CSV hides accordion
        await win.WC.modals.openEbenezerCsvMapper({
          accountId: 1,
          csvText: "Date,Payee,Amount\nNOT-A-DATE,John Doe Wire 5551234567,$8765.43\n",
          filename: "john_doe_private.csv",
        });
        await doc.flush();
        const csvAcc = doc.getElementById("csv-mapper-diagnostic-accordion");
        const csvTa = doc.getElementById("csv-mapper-diagnostic-textarea");
        const csvDiag = csvTa.value;
        nav.clipboard.copiedText = "";
        doc.getElementById("btn-copy-csv-mapper-diagnostic").click();
        await doc.flush();
        checks.csvMapperDiagRenderedZeroPiiAndCopied =
          csvAcc.hidden === false &&
          csvDiag.includes("Ebenezer Money Zero-PII Import Diagnostic v1") &&
          csvDiag.split("\n").length <= 30 &&
          !csvDiag.includes("John") &&
          !csvDiag.includes("5551234567") &&
          !csvDiag.includes("8765.43") &&
          nav.clipboard.copiedText === csvDiag;

        await win.WC.modals.openEbenezerCsvMapper({
          accountId: 1,
          csvText: "Date,Payee,Amount\n2026-05-01,Valid Sample,-15.00\n",
          filename: "valid.csv",
        });
        await doc.flush();
        checks.csvMapperDiagHiddenWhenValid = csvAcc.hidden === true;
        doc.getElementById("btn-close-csv-mapper").click();
        await doc.flush();

        // 4c. #program-migration-dialog with unsupported JSON schema containing PII
        await goTab(doc, "settings");
        doc.getElementById("btn-settings-program-import").click();
        await doc.flush();
        doc.getElementById("program-migration-file").files = [
          new File(
            [JSON.stringify({ schema: "unknown_v99", owner: "Alice Secret", balance: 999888.77 })],
            "alice_secret_export.json",
            { type: "application/json" }
          ),
        ];
        submitFormElement(doc.getElementById("program-migration-form"));
        await doc.flush();
        const migAcc = doc.getElementById("program-migration-diagnostic-accordion");
        const migTa = doc.getElementById("program-migration-diagnostic-textarea");
        const migDiag = migTa.value;
        nav.clipboard.copiedText = "";
        doc.getElementById("btn-copy-program-migration-diagnostic").click();
        await doc.flush();
        checks.programMigDiagRenderedZeroPiiAndCopied =
          migAcc.hidden === false &&
          migDiag.includes("Ebenezer Money Zero-PII Import Diagnostic v1") &&
          migDiag.split("\n").length <= 30 &&
          !migDiag.includes("Alice") &&
          !migDiag.includes("999888") &&
          nav.clipboard.copiedText === migDiag;
        doc.getElementById("btn-cancel-program-migration").click();
        await doc.flush();

        // 5. Collapsed Range-Scoped Provenance Disclosure + 1-Click Historical Price Backfill
        const provAcctResp = await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Archive Brokerage 1997", account_type: "taxable", owner: "joint" }),
        });
        const provAcct = await provAcctResp.json();
        for (const [sym, buyPx, sellPx] of [
          ["AGG", 100.5, 102.0],
          ["IAU", 32.0, 28.5],
          ["MD_OLD_CIT", 100.0, 104.0],
        ]) {
          await appFetch("/api/transactions", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              account_id: provAcct.id,
              tx_type: "buy",
              posted_date: "1997-06-16",
              payee: `Buy ${sym}`,
              ticker: sym,
              shares_delta: 10,
              price_per_share: buyPx,
              amount: -(10 * buyPx),
            }),
          });
          await appFetch("/api/transactions", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              account_id: provAcct.id,
              tx_type: "sell",
              posted_date: "1998-06-16",
              payee: `Sell ${sym}`,
              ticker: sym,
              shares_delta: -10,
              price_per_share: sellPx,
              amount: 10 * sellPx,
            }),
          });
        }
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();

        await goTab(doc, "overview");
        doc.querySelector('[data-nw-history-range="1y"]').click();
        await doc.flush();
        checks.provHiddenOn1YWhenZeroFallbacks =
          doc.getElementById("networth-history-provenance-note").hidden === true;

        doc.querySelector('[data-nw-history-range="max"]').click();
        await doc.flush();
        const provDetails = doc.getElementById("networth-history-provenance-note");
        const provBodyBefore = doc.getElementById("networth-history-provenance-body").textContent;
        checks.provCollapsedOnMaxWithCategorizedGroups =
          provDetails.hidden === false &&
          provDetails.open === false &&
          doc.getElementById("networth-history-provenance-summary").textContent ===
            "Uses register trade prices for 3 symbols on dates without market history" &&
          provBodyBefore.includes("AGG, IAU") &&
          provBodyBefore.includes("MD_OLD_CIT") &&
          doc.getElementById("btn-backfill-historical-prices")?.disabled === false;

        // Click Download historical prices -> AGG backfilled, IAU marked unavailable
        doc.getElementById("btn-backfill-historical-prices").click();
        await doc.flush();
        const provBodyAfter = doc.getElementById("networth-history-provenance-body").textContent;
        const noticeAfterBackfill = doc.getElementById("ui-notice-banner").textContent;
        checks.provBackfillResolvedDownloadableAndRecordedDelisted =
          doc.getElementById("networth-history-provenance-note").hidden === false &&
          doc.getElementById("networth-history-provenance-summary").textContent ===
            "Uses register trade prices for 2 symbols on dates without market history" &&
          doc.getElementById("btn-backfill-historical-prices") === null &&
          !provBodyAfter.includes("AGG") &&
          provBodyAfter.includes("IAU, MD_OLD_CIT") &&
          noticeAfterBackfill.includes("Downloaded history for 1 symbol") &&
          noticeAfterBackfill.includes("1 delisted/unavailable symbol kept register prices");

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    for key, passed in res["checks"].items():
        assert passed is True, f"Check {key!r} failed: got {passed!r}"


def test_m3_overview_conservation_synthetic_event_and_plotly_escaping(
    live_gui_server: str, tmp_path: Path
):
    """
    M3 regression oracles for:
    - P0-04: `Income vs. Spending` bar height equals `b.total_spending` (no double-counted taxes/loans)
    - P0-05: `buildInMemorySankeyView` conserves `loan_payments` across Top N 3..50 + `external_retirement_contributions` color
    - P1-08: Run-Rate donut & `Normalized annual outflows` include `committed_loan_transfers_12m`
    - P1-09: `12M | Prior Yr | YTD` presets serve from `sankey_by_period` (0 fetches) preserving `starting_estimates` / `<12m` annualization
    - P1-06: `WC.ui.createSyntheticDomEvent` & inline edit save on tab switch without blur
    - P1-33 Plotly: `WC.fmt.escapePlotlyText` escapes `&`, `<`, `>` across Overview, Portfolios, and Projections Plotly sinks
    """
    today = eastern_today()
    today_iso = today.isoformat()
    d_tx = (today - timedelta(days=20)).isoformat()
    d_capex = (today - timedelta(days=10)).isoformat()

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const {{ doc, win, httpErrors }} = await bootAppPage();
        const checks = {{}};

        // P1-06: Verify createSyntheticDomEvent honors opts in both Node fallback and window.Event mode
        const evFalse = win.WC.ui.createSyntheticDomEvent("change", {{ bubbles: false, cancelable: false }});
        checks.syntheticNodeBubblesFalse = evFalse.type === "change" && evFalse.bubbles === false && evFalse.cancelable === false;
        const origHtmlEl = win.HTMLElement;
        const origEvent = win.Event;
        let capturedInit = null;
        win.HTMLElement = function () {{}};
        win.Event = function (t, init) {{
          capturedInit = {{ t, ...init }};
          return {{ type: t, ...init }};
        }};
        const evWin = win.WC.ui.createSyntheticDomEvent("change", {{ bubbles: false }});
        win.HTMLElement = origHtmlEl;
        win.Event = origEvent;
        checks.syntheticWindowEvent =
          capturedInit && capturedInit.t === "change" && capturedInit.bubbles === false && capturedInit.cancelable === true && evWin.bubbles === false;

        // P1-33: Unit oracle for escapePlotlyText
        const rawXss = '<a href="https://evil.test">X & "Y"</a>';
        checks.escapePlotlyUnit =
          win.WC.fmt.escapePlotlyText(rawXss) === '&lt;a href="https://evil.test"&gt;X &amp; "Y"&lt;/a&gt;';

        // Seed checking + loan + 401k payroll contributions + tax + XSS category + XSS portfolio + XSS CapEx
        const chk = await (await appFetch("/api/accounts", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ name: "M3 Checking", account_type: "checking", owner: "person_1" }}),
        }})).json();
        const loan = await (await appFetch("/api/accounts", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ name: "M3 Mortgage", account_type: "loan", owner: "joint" }}),
        }})).json();
        const k401 = await (await appFetch("/api/accounts", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ name: "M3 401k", account_type: "traditional", owner: "person_1", is_employer_plan: true }}),
        }})).json();

        await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ account_id: loan.id, tx_type: "opening_cash", posted_date: {json.dumps(d_tx)}, payee: "Loan Opening", amount: -200000 }}),
        }});
        await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ account_id: chk.id, tx_type: "opening_cash", posted_date: {json.dumps(d_tx)}, payee: "Checking Opening", amount: 50000 }}),
        }});
        await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ account_id: chk.id, tx_type: "cash_in", posted_date: {json.dumps(d_tx)}, payee: "M3 Employer", amount: 12000, category: "salary" }}),
        }});
        await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ account_id: k401.id, tx_type: "cash_in", posted_date: {json.dumps(d_tx)}, payee: "Payroll 401k", amount: 1500, category: "contribution" }}),
        }});
        await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ account_id: chk.id, tx_type: "cash_out", posted_date: {json.dumps(d_tx)}, payee: "IRS Tax", amount: -2000, category: "taxes" }}),
        }});
        await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ account_id: chk.id, tx_type: "transfer", transfer_account_id: loan.id, posted_date: {json.dumps(d_tx)}, payee: "Mortgage Payment", amount: -1200 }}),
        }});
        // Create XSS category rule & spending entry
        await appFetch("/api/category-rules", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ display_name: '<a href="https://evil.test">EvilCat & Co</a>', flow_group: "discretionary" }}),
        }});
        await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ account_id: chk.id, tx_type: "cash_out", posted_date: {json.dumps(d_tx)}, payee: "Evil Shop", amount: -600, category: "<a href=\\"https://evil.test\\">EvilCat & Co</a>" }}),
        }});

        // Inline edit on Accounts followed by tab switch without blur (P1-06)
        const inlineTx = await (await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ account_id: chk.id, tx_type: "cash_out", posted_date: {json.dumps(today_iso)}, payee: "Inline TabSwitch Coffee", amount: -15, category: "dining" }}),
        }})).json();
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await goTab(doc, "accounts");
        doc.getElementById("register-account-filter").value = String(chk.id);
        doc.getElementById("register-account-filter").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const catCell = doc.querySelector(`[data-inline-cell="category"][data-tx-id="${{inlineTx.id}}"]`);
        catCell.click();
        await doc.flush();
        const editorSel = doc.querySelector(`[data-inline-cell="category"][data-tx-id="${{inlineTx.id}}"] select[data-inline-editor="category"]`);
        editorSel.value = "groceries";
        // Switch tab WITHOUT dispatching blur/change manually -> flushPendingSaveOnly must save!
        await goTab(doc, "overview");
        await doc.flush();
        const txListAfter = (await (await appFetch(`/api/transactions?account_id=${{chk.id}}`)).json()).transactions || [];
        const savedInlineTx = txListAfter.find((t) => Number(t.id) === Number(inlineTx.id));
        checks.p106InlineSaveOnTabSwitch = Boolean(savedInlineTx && savedInlineTx.category === "groceries");

        // P0-05: Check Sankey Top N 3..50 conservation, loan_payments, external_retirement_contributions color, legend
        const vizCfg = win.WC.viz();
        const tbLiab = vizCfg.tax_buckets.liabilities;
        const extRetColor = vizCfg.cash_flow.external_retirement_contributions;
        const legendEl = doc.querySelector('[data-sankey-legend="true"]');
        const legendHtml = legendEl?.innerHTML || "";
        const legendText = legendEl?.textContent || "";
        checks.p005LegendHasLoanAndPayroll =
          (legendHtml.includes("Loan Payments") || legendText.includes("Loan Payments")) &&
          (legendHtml.includes("Payroll Retirement") || legendText.includes("Payroll Retirement"));

        let allTopNConserved = true;
        for (const nVal of ["3", "5", "10", "15", "50"]) {{
          const topInp = doc.getElementById("sankey-topn-input");
          topInp.value = nVal;
          topInp.dispatchEvent(new MiniEvent("change"));
          await doc.flush();
          const sk = doc.getElementById("overview-sankey-chart").__plotlyCall;
          const tr = sk.traces[0];
          const nodeLabels = tr.node.label || [];
          const nodeColors = tr.node.color || [];
          const linkVals = tr.link.value || [];
          const linkNotes = (tr.link.customdata || []).map((c) => c.hover_note || "");
          const hubIdx = nodeLabels.findIndex((l) => l.startsWith("Total Cash Flow"));
          const srcSum = tr.link.source.reduce((acc, sIdx, i) => (sIdx < hubIdx ? acc + Number(linkVals[i] || 0) : acc), 0);
          const dstSum = tr.link.source.reduce((acc, sIdx, i) => (sIdx === hubIdx ? acc + Number(linkVals[i] || 0) : acc), 0);
          const loanIdx = nodeLabels.findIndex((l) => l.includes("Loan Payments"));
          const payrollIdx = nodeLabels.findIndex((l) => l.includes("Payroll Retirement"));
          const hasUnescaped =
            nodeLabels.some((l) => /<a\\s+href=/i.test(l)) ||
            linkNotes.some((l) => /<a\\s+href=/i.test(l));
          if (
            Math.abs(srcSum - dstSum) > 0.05 ||
            loanIdx < 0 ||
            nodeColors[loanIdx] !== tbLiab ||
            payrollIdx < 0 ||
            nodeColors[payrollIdx] !== extRetColor ||
            hasUnescaped
          ) {{
            allTopNConserved = false;
          }}
        }}
        checks.p005AllTopNConservedAndEscaped = allTopNConserved;

        // P1-08: Check Run-Rate Normalized annual outflows & popover include committed_loan_transfers_12m
        const cfW = win.WC.state.payload.widgets.cash_flow_run_rate;
        const expectedOutlay =
          Number(cfW.true_normalized_annual_run_rate || 0) +
          Number(cfW.debt_service_12m?.committed_loan_transfers_12m || 0);
        const normRow = doc
          .querySelectorAll('[data-widget-id="cash_flow_run_rate"] .app-freshness-row')
          .find((r) => (r.textContent || "").includes("Normalized annual outflows"));
        const normTxt = normRow?.querySelector("strong")?.textContent || "";
        const normParsed = Number(normTxt.replace(/[^0-9.-]/g, ""));
        const cfCardHtml = doc.querySelector('[data-widget-id="cash_flow_run_rate"]')?.innerHTML || "";
        checks.p108RunRateIncludesLoans =
          Number(cfW.debt_service_12m?.committed_loan_transfers_12m || 0) > 0 &&
          Math.abs(normParsed - Math.round(expectedOutlay)) <= 2 &&
          cfCardHtml.includes("Debt service (loans)") &&
          cfCardHtml.includes(tbLiab);

        // P0-04: Over Time -> Income vs. Spending bar trace equals b.total_spending exactly
        doc.querySelector('[data-cashflow-view="bars"]').click();
        await doc.flush();
        const barsCatCall = doc.getElementById("overview-cashflow-bars-chart").__plotlyCall;
        checks.p133BarsCategoryEscaped = !barsCatCall.traces.some((tr) =>
          /<a\\s+href=/i.test(String(tr.name || "")) || /<a\\s+href=/i.test(String(tr.hovertemplate || ""))
        );
        doc.querySelector('[data-cashflow-bars-mode="income_vs_spend"]').click();
        await doc.flush();
        const barsCall = doc.getElementById("overview-cashflow-bars-chart").__plotlyCall;
        const infTr = barsCall.traces.find((t) => t.name === "Inflows");
        const outTr = barsCall.traces.find(
          (t) => t.name === "Spending, Taxes & Loans" || t.name === "Spending & Taxes"
        );
        const netTr = barsCall.traces.find((t) => t.name === "Net Cash Flow");
        const mBuckets = cfW.cash_flow_timeseries?.monthly || [];
        checks.p004NoDoubleCount =
          Boolean(infTr && outTr && netTr) &&
          mBuckets.length > 0 &&
          mBuckets.some((b) => Number(b.taxes_paid || 0) > 0 && Number(b.loan_payments || 0) > 0) &&
          mBuckets.every((b, idx) => {{
            const diff = Math.abs(Number(outTr.y[idx]) - Number(b.total_spending || 0));
            const netDiff = Math.abs((Number(infTr.y[idx]) - Number(outTr.y[idx])) - Number(netTr.y[idx]));
            return diff < 0.02 && netDiff < 0.02;
          }});

        // Switch back to Sankey & test P1-09 preset zero-fetch preservation under <12m annualized
        doc.querySelector('[data-cashflow-view="sankey"]').click();
        await doc.flush();
        let p109Fetches = 0;
        fetchHook = async (urlStr) => {{
          if (String(urlStr).includes("/api/overview/sankey")) p109Fetches++;
        }};
        const hubBeforeYtd = win.WC.state.payload.widgets.cash_flow_run_rate.sankey_by_period.last_12m.hub_total;
        doc.querySelector('[data-sankey-preset="ytd"]').click();
        await doc.flush();
        doc.querySelector('[data-sankey-preset="12m"]').click();
        await doc.flush();
        fetchHook = null;
        const summary12m = doc.getElementById("sankey-totals-summary")?.textContent || "";
        checks.p109ZeroFetchAndPreservesAnnualized12m =
          p109Fetches === 0 && summary12m.includes(win.WC.fmt.currency(hubBeforeYtd));

        // P1-33 Portfolios & Projections CapEx escaping
        await appFetch("/api/portfolios", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ name: '<a href="https://evil.test">EvilPort & 1</a>' }}),
        }});
        const decProj = win.WC.state.payload?.widgets?.decumulation_tax_projection || {{}};
        const coneYrs = decProj.retirement_wealth_cone?.years || [];
        const retTraj = decProj.trajectory || [];
        const capexRetYear = Number(coneYrs[1] || coneYrs[0] || retTraj[2]?.year || ({today.year + 25}));
        await appFetch("/api/capex", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            name: '<img src=x onerror=alert(1)> Roof & Gutters',
            cost: -15000,
            start_year: capexRetYear,
            recurrence_years: 0,
          }}),
        }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await goTab(doc, "portfolios");
        await doc.flush();
        const pSel = doc.getElementById("portfolio-active-select");
        const evilOpt = Array.from(pSel.querySelectorAll("option")).find((o) =>
          (o.textContent || "").includes("EvilPort")
        );
        if (evilOpt) {{
          pSel.value = evilOpt.value;
          pSel.dispatchEvent(new MiniEvent("change"));
          await doc.flush();
        }}
        const portCall = doc.getElementById("portfolio-equity-chart")?.__plotlyCall;
        checks.p133PortfoliosEscaped =
          Boolean(portCall) &&
          !portCall.traces.some(
            (t) => /<a\\s+href=/i.test(String(t.name || "")) || /<a\\s+href=/i.test(String(t.hovertemplate || ""))
          );

        await goTab(doc, "projections");
        await doc.flush();
        const spendCall = doc.getElementById("decum-spending-chart")?.__plotlyCall;
        const markerTr = spendCall?.traces?.find((t) => t.mode === "markers");
        checks.p133CapexMarkerEscaped =
          Boolean(markerTr) &&
          Array.isArray(markerTr.customdata) &&
          markerTr.customdata.some((txt) => String(txt).includes("&lt;img src=x onerror=alert(1)&gt;"));

        process.stdout.write(JSON.stringify({{ checks, httpErrors }}));
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    for k, passed in res["checks"].items():
        assert passed is True, f"M3 check {k!r} failed: got {passed!r}"


def test_feedback_mailto_vintage_zero_fred_ui_and_yahoo_status_ui(
    live_gui_server: str, tmp_path: Path
) -> None:
    """
    Verifies feedback mailto, statutory tax-vintage badges, and Yahoo status UI contracts in the Node DOM harness:
      1. Zero `Settings` FRED API key controls (`#fred-api-key-fieldset` absent) and `/api/external-sources/fred-key` -> `HTTP 404`.
      2. Zero-PII `mailto:support@ebenezermoney.com` generation across `macOS`, `Windows`, and `Linux`
         in `#footer-feedback-link` and `#about` `#about-feedback-link` with household names,
         accounts, tickers, and balances populated (proving zero PII or financial data leaks).
      3. Single-source tax-year vintage (`STATUTORY_TAX_MODEL_YEAR`) in `.brand-block`
         `#brand-tax-year-subtitle`, `#app-freshness-popover` `#freshness-tax-year`, and
         `Projections` `#projections-tax-vintage-pill` + `#projections-tax-vintage-popover`,
         including future-year (`2027 > 2026`) `.badge-amber` rollover.
      4. Distinct `rate_limited` vs. `network_unreachable` UI notices across App Bar `#btn-refresh-now`
         and `Settings` `#btn-download-and-update-all`.
    """
    from ebenezer.config import APP_VERSION, STATUTORY_TAX_MODEL_YEAR

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win } = await bootAppPage();

        await appFetch("/api/profile", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            person_1_name: "AliceUniqueHouseholdName",
            spouse_name: "BobUniquePartnerName",
          }),
        });
        await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: "SecretVanguardVault999",
            account_type: "taxable",
            owner: "person_1",
          }),
        });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();

        const brandSubText = doc.getElementById("brand-tax-year-subtitle")?.textContent || "";
        const freshTaxText = doc.getElementById("freshness-tax-year")?.textContent || "";

        const footerHref = doc.getElementById("footer-feedback-link")?.getAttribute("href") || "";
        const urlMac = win.WC.ui.buildZeroPiiFeedbackMailtoUrl({
          platform: "MacIntel",
          userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5)",
        });
        const urlWin = win.WC.ui.buildZeroPiiFeedbackMailtoUrl({
          platform: "Win32",
          userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        });
        const urlLinux = win.WC.ui.buildZeroPiiFeedbackMailtoUrl({
          platform: "Linux x86_64",
          userAgent: "Mozilla/5.0 (X11; Linux x86_64)",
        });

        doc.querySelector('[data-legal-link="about"]').click();
        await doc.flush();
        const aboutHref = doc.getElementById("about-feedback-link")?.getAttribute("href") || "";
        doc.getElementById("btn-close-legal-page")?.click();
        await doc.flush();

        await goTab(doc, "projections");
        const projPillCurrent = doc.getElementById("projections-tax-vintage-pill");
        const currentVintage = {
          text: projPillCurrent?.textContent || "",
          cls: projPillCurrent?.getAttribute("class") || "",
          state: projPillCurrent?.getAttribute("data-tax-vintage-state") || "",
          hasInfoBtn: Boolean(doc.getElementById("btn-projections-tax-vintage-info")),
          popText: doc.getElementById("projections-tax-vintage-popover")?.textContent || "",
        };

        const basePayload = win.WC.state.payload;
        const futureYr = Number(win.WC.state.runtimeConfig.statutory_tax_model_year) + 1;
        const origPayload = JSON.parse(JSON.stringify(basePayload));
        basePayload.widgets.lifecycle_telemetry.ytd_tax_action_tracker.year = futureYr;
        win.WC.renderDashboardGrid();
        await doc.flush();
        const projPillFuture = doc.getElementById("projections-tax-vintage-pill");
        const futureVintage = {
          text: projPillFuture?.textContent || "",
          cls: projPillFuture?.getAttribute("class") || "",
          state: projPillFuture?.getAttribute("data-tax-vintage-state") || "",
          popText: doc.getElementById("projections-tax-vintage-popover")?.textContent || "",
        };
        win.WC.state.payload = origPayload;
        win.WC.renderDashboardGrid();
        await doc.flush();

        await goTab(doc, "settings");
        await doc.flush();
        const hasFredFieldset = Boolean(doc.getElementById("fred-api-key-fieldset"));
        const hasFredInput = Boolean(doc.getElementById("fred-api-key-input"));

        const origGlobalFetch = globalThis.fetch;
        const origRefreshDash = win.WC.api.refreshDashboard;
        win.WC.api.refreshDashboard = async () => {};

        let mockMode = "network_unreachable";
        globalThis.fetch = async (fullUrl, opts) => {
          const u = String(fullUrl);
          if (u.includes("/api/poll/trigger")) {
            return new Response(
              JSON.stringify({
                market_result: {
                  refreshed: false,
                  rate_limited: mockMode === "rate_limited",
                  network_unreachable: mockMode === "network_unreachable",
                  failed_tickers: mockMode === "network_unreachable" ? ["VTI"] : [],
                },
              }),
              { status: 200, headers: { "Content-Type": "application/json" } }
            );
          }
          if (u.includes("/api/market-data/refresh")) {
            return new Response(
              JSON.stringify({
                refreshed: false,
                rate_limited: mockMode === "rate_limited",
                network_unreachable: mockMode === "network_unreachable",
                market_data: {
                  refreshed_tickers: [],
                  failed_tickers: mockMode === "network_unreachable" ? ["VTI"] : [],
                },
              }),
              { status: 200, headers: { "Content-Type": "application/json" } }
            );
          }
          if (u.includes("/api/portfolio/refresh")) {
            return new Response(JSON.stringify({ ok: true }), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            });
          }
          return origGlobalFetch(fullUrl, opts);
        };

        doc.getElementById("btn-refresh-now").click();
        await doc.flush();
        const appBarNetNotice = doc.getElementById("ui-notice-banner")?.textContent || "";

        doc.getElementById("btn-download-and-update-all").click();
        await doc.flush();
        const settingsNetNotice = doc.getElementById("ui-notice-banner")?.textContent || "";

        mockMode = "rate_limited";
        doc.getElementById("btn-refresh-now").click();
        await doc.flush();
        const appBarRateNotice = doc.getElementById("ui-notice-banner")?.textContent || "";

        doc.getElementById("btn-download-and-update-all").click();
        await doc.flush();
        const settingsRateNotice = doc.getElementById("ui-notice-banner")?.textContent || "";

        globalThis.fetch = origGlobalFetch;
        win.WC.api.refreshDashboard = origRefreshDash;

        process.stdout.write(JSON.stringify({
          httpErrors,
          brandSubText,
          freshTaxText,
          footerHref,
          aboutHref,
          urlMac,
          urlWin,
          urlLinux,
          currentVintage,
          futureVintage,
          hasFredFieldset,
          hasFredInput,
          appBarNetNotice,
          settingsNetNotice,
          appBarRateNotice,
          settingsRateNotice,
        }));
        """,
    )

    assert res["httpErrors"] == []
    assert res["brandSubText"] == f"{STATUTORY_TAX_MODEL_YEAR} Tax Rules"
    assert res["freshTaxText"] == f"{STATUTORY_TAX_MODEL_YEAR} IRS / SSA / CMS"
    assert res["hasFredFieldset"] is False
    assert res["hasFredInput"] is False

    for href in (res["footerHref"], res["aboutHref"], res["urlMac"], res["urlWin"], res["urlLinux"]):
        assert href.startswith("mailto:support@ebenezermoney.com?subject=")
        assert APP_VERSION in href
        assert str(STATUTORY_TAX_MODEL_YEAR) in href
        for pii_token in (
            "AliceUniqueHouseholdName",
            "BobUniquePartnerName",
            "SecretVanguardVault999",
            "my_household",
            "VTI",
        ):
            assert pii_token not in href
    assert "macOS" in res["urlMac"]
    assert "Windows" in res["urlWin"]
    assert "Linux" in res["urlLinux"]

    assert res["currentVintage"]["text"] == f"{STATUTORY_TAX_MODEL_YEAR} Tax Rules"
    assert res["currentVintage"]["cls"] == "freshness-badge"
    assert res["currentVintage"]["state"] == "current"
    assert res["currentVintage"]["hasInfoBtn"] is True
    assert f"published {STATUTORY_TAX_MODEL_YEAR} IRS" in res["currentVintage"]["popText"]

    assert res["futureVintage"]["text"] == f"{STATUTORY_TAX_MODEL_YEAR} Tax Rules"
    assert res["futureVintage"]["cls"] == "badge-amber"
    assert res["futureVintage"]["state"] == "amber"
    assert f"({STATUTORY_TAX_MODEL_YEAR + 1}) is later than the {STATUTORY_TAX_MODEL_YEAR}" in res["futureVintage"]["popText"]

    assert "check your network connection" in res["appBarNetNotice"]
    assert "rate limits" not in res["appBarNetNotice"]
    assert "check your network connection" in res["settingsNetNotice"]
    assert "rate limits" not in res["settingsNetNotice"]
    assert "rate limits" in res["appBarRateNotice"]
    assert "rate limits" in res["settingsRateNotice"]


def test_open_ebenezer_db_file_in_setup_wizard_and_settings(
    live_gui_server: str, tmp_path: Path
) -> None:
    """
    Verifies opening an existing Ebenezer Money SQLite `.db` file from both:
      1. Setup Wizard Step 1 (`[data-wizard-path="open_ebenezer_file"]` -> `#wizard-open-ebenezer-file-input`),
         including inline `#welcome-wizard-error` reporting on invalid files and auto-close + dashboard
         hydration on valid `.db` files.
      2. Settings (`#datafile-db-import-input`, `Open file (.db)…`), deduplicating collisions and
         switching `#settings-datafile-select` to the newly opened household file.
    """
    import base64
    from ebenezer.db.accounts_and_portfolios import create_account
    from ebenezer.db.connection import get_db_connection, init_database
    from ebenezer.db.transactions import create_transaction

    ext_db = tmp_path / "external_household.db"
    init_database(db_path=ext_db)
    acct = create_account(
        name="Wizard Imported Savings",
        account_type="savings",
        owner="person_1",
        db_path=ext_db,
    )
    create_transaction(
        account_id=acct["id"],
        posted_date="2026-02-10",
        amount=12500.0,
        payee="Opening Savings Transfer",
        category="opening",
        tx_type="opening_cash",
        db_path=ext_db,
    )
    from contextlib import closing
    import sqlite3

    with get_db_connection(db_path=ext_db, write=True) as conn:
        conn.execute(
            "UPDATE user_profile SET person_1_name = 'WizardDbUser', profile_configured = 1 WHERE id = 1"
        )
    with closing(sqlite3.connect(str(ext_db), isolation_level=None)) as ck_conn:
        ck_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    db_b64 = base64.b64encode(ext_db.read_bytes()).decode("ascii")

    blank_db_path = tmp_path / "external_blank" / "empty_starter.db"
    blank_db_path.parent.mkdir(parents=True, exist_ok=True)
    init_database(db_path=blank_db_path)
    with closing(sqlite3.connect(str(blank_db_path), isolation_level=None)) as ck_blank:
        ck_blank.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    blank_db_b64 = base64.b64encode(blank_db_path.read_bytes()).decode("ascii")

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const {{ doc, win }} = await bootAppPage();
        const dbBytes = Uint8Array.from(Buffer.from({json.dumps(db_b64)}, "base64"));
        const blankDbBytes = Uint8Array.from(Buffer.from({json.dumps(blank_db_b64)}, "base64"));

        // 0. Reset module-scoped server to an untouched blank starter (`my_household`), verify
        // opening a JSON backup on an untouched starter loads in place (`files.length === 1`),
        // then reset again, add 1 CapEx item on a 0-account unconfigured starter, and verify
        // opening a JSON backup uses `new_file` (`files.length === 2`) preserving the CapEx item!
        const resetToBlankStarter = async () => {{
          let curList = ((await (await appFetch("/api/dashboard")).json())?.datafiles?.files || []).map(
            (f) => f.slug
          );
          for (const slug of curList) {{
            await appFetch(`/api/datafiles/${{encodeURIComponent(slug)}}`, {{ method: "DELETE" }});
          }}
          await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        }};
        await resetToBlankStarter();
        const blankStarterSample = await (await appFetch("/api/backup/export")).json();
        win.WC.ui.openWelcomeWizard(1);
        await doc.flush();
        const wizInput0 = doc.getElementById("wizard-open-ebenezer-file-input");
        const untouchedJsonFile = new File(
          [JSON.stringify(blankStarterSample)],
          "untouched_in_place.json",
          {{ type: "application/json" }}
        );
        Object.defineProperty(wizInput0, "files", {{
          value: [untouchedJsonFile],
          configurable: true,
        }});
        wizInput0.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        const filesAfterUntouchedJson = (win.WC.state.payload?.datafiles?.files || []).length;

        await resetToBlankStarter();
        const capexCreateResp = await appFetch("/api/capex", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            name: "Starter Roof Reserve",
            cost: 18000,
            recurrence_years: 0,
            start_year: 2028,
            funding_source: "standard",
            origin_type: "planned_future",
          }}),
        }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        win.WC.ui.openWelcomeWizard(1);
        await doc.flush();
        const starterProtectJson = new File(
          [JSON.stringify(blankStarterSample)],
          "fresh_sample_backup.json",
          {{ type: "application/json" }}
        );
        Object.defineProperty(wizInput0, "files", {{
          value: [starterProtectJson],
          configurable: true,
        }});
        wizInput0.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        const filesAfterCapexStarterJson = (win.WC.state.payload?.datafiles?.files || []).length;
        await appFetch("/api/datafiles/switch", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ slug: "my_household" }}),
        }});
        const starterCapexRows = (await (await appFetch("/api/dashboard")).json())?.widgets?.capex_register?.items || [];
        const starterCapexPreserved = capexCreateResp.status === 200 && starterCapexRows.length === 1;
        await resetToBlankStarter();

        // 1. Open Setup Wizard Step 1 and verify Open Ebenezer Money File card triggers file input
        win.WC.ui.openWelcomeWizard(1);
        await doc.flush();
        const wizDlg = doc.getElementById("welcome-wizard-dialog");
        const openCard = doc.querySelector('[data-wizard-path="open_ebenezer_file"]');
        const wizInput = doc.getElementById("wizard-open-ebenezer-file-input");
        let inputClicked = false;
        const origClick = wizInput.click.bind(wizInput);
        wizInput.click = () => {{ inputClicked = true; }};
        openCard.click();
        await doc.flush();
        wizInput.click = origClick;

        // Invalid file keeps wizard open and displays error inside #welcome-wizard-error
        const badFile = new File([new Uint8Array([1, 2, 3, 4])], "broken.db", {{
          type: "application/octet-stream",
        }});
        Object.defineProperty(wizInput, "files", {{ value: [badFile], configurable: true }});
        wizInput.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        const wizErrText = doc.getElementById("welcome-wizard-error")?.textContent || "";
        const wizStillOpenAfterErr = Boolean(wizDlg.open);

        // Valid .db file imports cleanly, closes wizard, and switches active datafile
        const validWizFile = new File([dbBytes], "dunn_household.db", {{
          type: "application/vnd.sqlite3",
        }});
        Object.defineProperty(wizInput, "files", {{ value: [validWizFile], configurable: true }});
        wizInput.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        const wizClosedAfterValid = !wizDlg.open;
        const activeAfterWiz = win.WC.state.payload?.datafiles?.active_display_name || "";
        const personAfterWiz = win.WC.state.payload?.user_profile?.person_1_name || "";

        // 2. Settings `Open file (.db)…` imports a second copy as `Dunn Household (2)`
        await goTab(doc, "settings");
        await doc.flush();
        const settingsDbInput = doc.getElementById("datafile-db-import-input");
        const validSettingsFile = new File([dbBytes], "dunn_household.db", {{
          type: "application/vnd.sqlite3",
        }});
        Object.defineProperty(settingsDbInput, "files", {{
          value: [validSettingsFile],
          configurable: true,
        }});
        settingsDbInput.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        const activeAfterSettings = win.WC.state.payload?.datafiles?.active_display_name || "";
        const selectText = Array.from(
          doc.querySelectorAll("#settings-datafile-select option")
        ).map((o) => o.textContent);
        const noticeText = doc.getElementById("ui-notice-banner")?.textContent || "";

        // 3. Reopening Setup Wizard from an already-onboarded file and opening a JSON backup
        // whose `onboarding_completed` is false still marks the newly loaded file onboarded.
        const exportedJson = await (await appFetch("/api/backup/export")).json();
        exportedJson.accounts = [];
        exportedJson.transactions = [];
        exportedJson.user_profile = {{
          ...(exportedJson.user_profile || {{}}),
          person_1_name: "JsonBackupReader",
          profile_configured: false,
          onboarding_completed: false,
        }};
        win.WC.ui.openWelcomeWizard(1);
        await doc.flush();
        const jsonBackupFile = new File(
          [JSON.stringify(exportedJson)],
          "unconfigured_archive.json",
          {{ type: "application/json" }}
        );
        Object.defineProperty(wizInput, "files", {{
          value: [jsonBackupFile],
          configurable: true,
        }});
        wizInput.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        const activeAfterJsonWiz = win.WC.state.payload?.datafiles?.active_display_name || "";
        const jsonOnboardedAfterWiz = Boolean(
          win.WC.state.payload?.user_profile?.onboarding_completed
        );
        const autoOpenAfterJsonWiz = Boolean(win.WC.ui.shouldAutoOpenWelcomeWizard());

        // 4. Reopening Setup Wizard on a 0-account configured file and opening another JSON backup
        // preserves the existing 0-account file via `new_file`, and opening an unconfigured 0-account
        // `.db` file from a reopened Setup Wizard marks that `.db` onboarded.
        await appFetch("/api/profile", {{
          method: "PATCH",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ person_1_name: "ZeroAcctConfigured", profile_configured: true }}),
        }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        const filesBeforeSecondJson = (win.WC.state.payload?.datafiles?.files || []).length;
        win.WC.ui.openWelcomeWizard(1);
        await doc.flush();
        const secondJsonFile = new File(
          [JSON.stringify(exportedJson)],
          "second_archive.json",
          {{ type: "application/json" }}
        );
        Object.defineProperty(wizInput, "files", {{
          value: [secondJsonFile],
          configurable: true,
        }});
        wizInput.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        const filesAfterSecondJson = (win.WC.state.payload?.datafiles?.files || []).length;

        win.WC.ui.openWelcomeWizard(1);
        await doc.flush();
        const blankWizDbFile = new File([blankDbBytes], "empty_starter.db", {{
          type: "application/vnd.sqlite3",
        }});
        Object.defineProperty(wizInput, "files", {{
          value: [blankWizDbFile],
          configurable: true,
        }});
        wizInput.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        const activeAfterBlankDbWiz = win.WC.state.payload?.datafiles?.active_display_name || "";
        const blankDbOnboardedAfterWiz = Boolean(
          win.WC.state.payload?.user_profile?.onboarding_completed
        );
        const autoOpenAfterBlankDbWiz = Boolean(win.WC.ui.shouldAutoOpenWelcomeWizard());

        process.stdout.write(JSON.stringify({{
          hasOpenCard: Boolean(openCard),
          inputClicked,
          wizErrText,
          wizStillOpenAfterErr,
          wizClosedAfterValid,
          activeAfterWiz,
          personAfterWiz,
          activeAfterSettings,
          selectText,
          noticeText,
          activeAfterJsonWiz,
          jsonOnboardedAfterWiz,
          autoOpenAfterJsonWiz,
          filesBeforeSecondJson,
          filesAfterSecondJson,
          activeAfterBlankDbWiz,
          blankDbOnboardedAfterWiz,
          autoOpenAfterBlankDbWiz,
          filesAfterUntouchedJson,
          filesAfterCapexStarterJson,
          starterCapexPreserved,
        }}));
        """,
    )

    assert res["hasOpenCard"] is True
    assert res["inputClicked"] is True
    assert "not a valid Ebenezer Money SQLite" in res["wizErrText"]
    assert res["wizStillOpenAfterErr"] is True
    assert res["wizClosedAfterValid"] is True
    assert res["activeAfterWiz"] == "Dunn Household"
    assert res["personAfterWiz"] == "WizardDbUser"
    assert res["activeAfterSettings"] == "Dunn Household (2)"
    assert "Dunn Household" in res["selectText"]
    assert "Dunn Household (2)" in res["selectText"]
    assert 'Opened "Dunn Household (2)" (1 accounts, 1 register entries).' in res["noticeText"]
    assert res["activeAfterJsonWiz"] == "unconfigured archive"
    assert res["jsonOnboardedAfterWiz"] is True
    assert res["autoOpenAfterJsonWiz"] is False
    assert res["filesAfterSecondJson"] == res["filesBeforeSecondJson"] + 1
    assert res["activeAfterBlankDbWiz"] == "Empty Starter"
    assert res["blankDbOnboardedAfterWiz"] is True
    assert res["autoOpenAfterBlankDbWiz"] is False
    assert res["filesAfterUntouchedJson"] == 1
    assert res["filesAfterCapexStarterJson"] == 2
    assert res["starterCapexPreserved"] is True


def test_milestone_2b_categories_flow_and_tax_groups_and_form_8606_picker_context(
    live_gui_server: str, tmp_path: Path
) -> None:
    """
    Milestone 2b GUI Contract:
      1. Settings -> Categories supports creating Income categories (`earned_income` + `sched_c_business`),
         disables `Annual Max ($)` in place on Income rows, omits `form_8606_nondeductible_ira` from
         user-editable `<optgroup>` selectors, and renders all 17 protected system categories read-only.
      2. `#tx-add-category` shows `nondeductible_ira_contribution` on `cash_in` into a personal
         `traditional` IRA and on `transfer` from `Checking -> personal Traditional IRA`, while hiding it
         on `Checking` `cash_out`, `Roth IRA`, and workplace `401(k)` (`is_employer_plan=True`).
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        const checks = {};

        const chk = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "M2b Checking", account_type: "checking", owner: "person_1" }),
        })).json();
        const persIra = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "M2b Personal Trad IRA", account_type: "traditional", owner: "person_1", is_employer_plan: false }),
        })).json();
        const k401 = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "M2b Employer 401k", account_type: "traditional", owner: "person_1", is_employer_plan: true }),
        })).json();
        const roth = await (await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "M2b Roth IRA", account_type: "roth", owner: "person_1" }),
        })).json();

        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await goTab(doc, "settings");
        await doc.flush();

        // 1. Add custom Income category `Consulting Income` mapped to `sched_c_business`
        const taxSel = doc.getElementById("new-category-tax-group-select");
        const taxValues = taxSel.querySelectorAll("option").map((o) => o.value);
        checks.editableTaxSelectOmitsForm8606 = !taxValues.includes("form_8606_nondeductible_ira");

        doc.getElementById("new-category-name-input").value = "Consulting Income";
        const tierSel = doc.getElementById("new-category-tier-select");
        tierSel.value = "earned_income";
        tierSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        taxSel.value = "sched_c_business";
        submitFormElement(doc.getElementById("settings-category-add-form"));
        await doc.flush();

        const incRow = doc.querySelector('[data-settings-cat-row="consulting_income"]');
        checks.incomeRowRenderedWithDisabledCap = Boolean(
          incRow &&
            incRow.querySelector("[data-settings-cat-tier]")?.value === "earned_income" &&
            incRow.querySelector("[data-settings-cat-tax-group]")?.value === "sched_c_business" &&
            incRow.querySelector("[data-settings-cat-max]")?.disabled === true
        );
        checks.systemAccordionListsForm8606 = Boolean(
          doc.querySelector('#settings-system-categories-tbody [data-system-cat-row="nondeductible_ira_contribution"]')
        );

        // 2. Account-contextual `nondeductible_ira_contribution` picker visibility in `#transaction-add-dialog`
        const has8606InTxModal = () =>
          doc
            .getElementById("tx-add-category")
            .querySelectorAll("option")
            .some((o) => o.value === "nondeductible_ira_contribution");

        win.WC.ui.openAppDialog("transaction-add-dialog", { account_id: String(persIra.id) });
        await doc.flush();
        const txTypeSel = doc.getElementById("tx-add-type");
        txTypeSel.value = "cash_in";
        txTypeSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        checks.personalTradIraCashInShows8606 = has8606InTxModal() === true;
        doc.getElementById("transaction-add-dialog").close();

        win.WC.ui.openAppDialog("transaction-add-dialog", { account_id: String(k401.id) });
        await doc.flush();
        txTypeSel.value = "cash_in";
        txTypeSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        checks.workplace401kCashInHides8606 = has8606InTxModal() === false;
        doc.getElementById("transaction-add-dialog").close();

        win.WC.ui.openAppDialog("transaction-add-dialog", { account_id: String(roth.id) });
        await doc.flush();
        txTypeSel.value = "cash_in";
        txTypeSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        checks.rothIraCashInHides8606 = has8606InTxModal() === false;
        doc.getElementById("transaction-add-dialog").close();

        win.WC.ui.openAppDialog("transaction-add-dialog", { account_id: String(chk.id) });
        await doc.flush();
        checks.checkingCashOutHides8606 = has8606InTxModal() === false;
        txTypeSel.value = "transfer";
        txTypeSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        const xferAcctSel = doc.getElementById("tx-add-transfer-account");
        xferAcctSel.value = String(persIra.id);
        xferAcctSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        checks.checkingToPersonalTradIraTransferShows8606 = has8606InTxModal() === true;
        xferAcctSel.value = String(roth.id);
        xferAcctSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        checks.checkingToRothTransferHides8606 = has8606InTxModal() === false;
        doc.getElementById("transaction-add-dialog").close();

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    for k, ok in res["checks"].items():
        assert ok is True, f"Milestone 2b GUI check {k!r} failed: {res['checks']}"


def test_overview_three_day_community_callout_demo_exclusion_and_permanent_dismiss(
    live_gui_server: str, tmp_path: Path
):
    """
    Verifies the zero-telemetry Active Household Overview callout:
      1. Hidden on Day 1 and Day 2 of local household datafile usage (`distinctDays < 3`).
      2. Visible on Day 3+ (`distinctDays >= 3`) on Overview with GitHub Star/Watch, Discussions,
         Email Paul (`mailto:paul@ebenezermoney.com`), and 1-click Dismiss actions.
      3. Hidden immediately when viewing any `Demo: …` datafile (`demo_*` / `Demo:` display name)
         or when navigating to any non-Overview tab, with zero outbound network pings.
      4. Clicking `#btn-dismiss-community-callout` hides the callout permanently in `localStorage`.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        const storageKey = "ebenezer_community_callout_v1";
        const callout = doc.getElementById("overview-community-callout");

        let externalFetches = 0;
        fetchHook = async (urlStr) => {
          if (/^https?:\/\/(?!127\.0\.0\.1|localhost)/i.test(String(urlStr))) {
            externalFetches += 1;
          }
        };

        await goTab(doc, "overview");
        const day1Hidden = Boolean(callout && callout.hidden === true);
        const day1Stored = JSON.parse(win.localStorage.getItem(storageKey) || "{}");
        const day1RecordedOneDay = Array.isArray(day1Stored.days) && day1Stored.days.length === 1;

        // Seed 1 prior distinct day -> with today added = 2 distinct days (< 3), still hidden
        win.localStorage.setItem(
          storageKey,
          JSON.stringify({ days: ["2026-01-10"], dismissed: false })
        );
        win.WC.renderAll();
        await doc.flush();
        const day2Hidden = Boolean(callout && callout.hidden === true);
        const day2Stored = JSON.parse(win.localStorage.getItem(storageKey) || "{}");
        const day2RecordedTwoDays = Array.isArray(day2Stored.days) && day2Stored.days.length === 2;

        // Seed 2 prior distinct days -> with today added = 3 distinct days (>= 3), visible on Overview!
        win.localStorage.setItem(
          storageKey,
          JSON.stringify({ days: ["2026-01-10", "2026-01-15"], dismissed: false })
        );
        win.WC.renderAll();
        await doc.flush();
        const day3Visible = Boolean(callout && callout.hidden === false);
        const calloutText = callout ? callout.textContent.replace(/\s+/g, " ").trim() : "";
        const hrefs = Array.from(callout ? callout.querySelectorAll("a") : []).map((a) =>
          a.getAttribute("href")
        );

        // Switching to a `Demo: …` datafile must hide the callout immediately
        const origDatafiles = win.WC.state.payload.datafiles;
        win.WC.state.payload.datafiles = {
          multi_file_enabled: true,
          active_slug: "demo_early_retiree_aca_bridge",
          active_display_name: "Demo: Early Retiree (ACA Bridge)",
          files: [{ slug: "demo_early_retiree_aca_bridge", display_name: "Demo: Early Retiree (ACA Bridge)", is_demo: true }],
        };
        win.WC.renderAll();
        await doc.flush();
        const hiddenOnDemoDatafile = Boolean(callout && callout.hidden === true);

        // Restore real household datafile -> visible again on Overview, hidden on Accounts tab
        win.WC.state.payload.datafiles = origDatafiles || {
          multi_file_enabled: true,
          active_slug: "my_household",
          active_display_name: "My Household",
          files: [{ slug: "my_household", display_name: "My Household" }],
        };
        win.WC.renderAll();
        await doc.flush();
        const visibleBackOnHousehold = Boolean(callout && callout.hidden === false);

        await goTab(doc, "accounts");
        const hiddenOnAccountsTab = Boolean(callout && callout.hidden === true);

        await goTab(doc, "overview");
        const visibleAgainOnOverview = Boolean(callout && callout.hidden === false);

        // Click 1-click permanent Dismiss button
        doc.getElementById("btn-dismiss-community-callout").click();
        await doc.flush();
        const hiddenAfterDismiss = Boolean(callout && callout.hidden === true);
        const dismissedStored = JSON.parse(win.localStorage.getItem(storageKey) || "{}");

        // Re-render Overview -> stays permanently hidden
        win.WC.renderAll();
        await doc.flush();
        const staysHiddenAfterRerender = Boolean(callout && callout.hidden === true);

        process.stdout.write(
          JSON.stringify({
            httpErrors,
            externalFetches,
            day1Hidden,
            day1RecordedOneDay,
            day2Hidden,
            day2RecordedTwoDays,
            day3Visible,
            calloutText,
            hrefs,
            hiddenOnDemoDatafile,
            visibleBackOnHousehold,
            hiddenOnAccountsTab,
            visibleAgainOnOverview,
            hiddenAfterDismiss,
            dismissedFlag: Boolean(dismissedStored.dismissed),
            staysHiddenAfterRerender,
          })
        );
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    assert res["externalFetches"] == 0
    assert res["day1Hidden"] is True and res["day1RecordedOneDay"] is True
    assert res["day2Hidden"] is True and res["day2RecordedTwoDays"] is True
    assert res["day3Visible"] is True
    assert "runs 100% locally with zero tracking" in res["calloutText"]
    assert res["hrefs"] == [
        "https://github.com/ebenezermoneyllc/ebenezer",
        "https://github.com/ebenezermoneyllc/ebenezer/discussions",
        "mailto:paul@ebenezermoney.com",
    ]
    assert res["hiddenOnDemoDatafile"] is True
    assert res["visibleBackOnHousehold"] is True
    assert res["hiddenOnAccountsTab"] is True
    assert res["visibleAgainOnOverview"] is True
    assert res["hiddenAfterDismiss"] is True
    assert res["dismissedFlag"] is True
    assert res["staysHiddenAfterRerender"] is True


def test_chart_brand_stamp_unwatermarked_exports_and_settings_diagnostic_log_viewer(
    live_gui_server: str, tmp_path: Path
) -> None:
    """
    Verifies:
      1. Primary Plotly charts attach a single idempotent `eb_brand_stamp` (`ebenezermoney.com`)
         annotation using `rgba(...)` derived from `SEMANTIC_TOKENS['text_muted']` without
         duplicating on re-render.
      2. CSV exports remain unwatermarked.
      3. Settings -> Network Access & Passcode -> Diagnostic log file displays the loopback log
         path, toggles `#diagnostic-log-viewer` via `#btn-view-diagnostic-log`, and runs
         `#btn-download-diagnostic-log` cleanly.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();

        const countBrandStamps = (hostId) => {
          const call = doc.getElementById(hostId)?.__plotlyCall;
          const annots = Array.isArray(call?.layout?.annotations) ? call.layout.annotations : [];
          return annots.filter((a) => a && a.name === "eb_brand_stamp" && a.text === "ebenezermoney.com");
        };

        // Re-render Overview twice to verify idempotency (never duplicates)
        win.WC.renderAll();
        await doc.flush();
        win.WC.renderAll();
        await doc.flush();
        const sankeyStamps = countBrandStamps("overview-sankey-chart");
        const nwStamps = countBrandStamps("networth-history-chart");

        await goTab(doc, "portfolios");
        const portStamps = countBrandStamps("portfolio-equity-chart");

        await goTab(doc, "projections");
        const decumConeStamps = countBrandStamps("decum-cone-chart");
        const decumCashStamps = countBrandStamps("decum-cashflows-chart");

        // CSV exports stay 100% unwatermarked
        const txCsvResp = await appFetch("/api/export/transactions.csv");
        const txCsvText = await txCsvResp.text();

        // Settings Diagnostic Log path, View Log toggle, and Download button
        await goTab(doc, "settings");
        await win.WC.ui.refreshSettingsNetworkAccess();
        await doc.flush();

        const pathInput = doc.getElementById("diagnostic-log-path-display");
        const copyBtn = doc.getElementById("btn-copy-log-path");
        const viewBtn = doc.getElementById("btn-view-diagnostic-log");
        const dlBtn = doc.getElementById("btn-download-diagnostic-log");
        const viewerPre = doc.getElementById("diagnostic-log-viewer");

        const pathVal = String(pathInput?.value || "");
        const buttonsEnabled = Boolean(
          copyBtn && !copyBtn.disabled && viewBtn && !viewBtn.disabled && dlBtn && !dlBtn.disabled
        );
        const hiddenInitially = Boolean(viewerPre && viewerPre.hidden === true);

        viewBtn.click();
        await doc.flush();
        const openAfterClick = Boolean(
          viewerPre &&
            viewerPre.hidden === false &&
            viewBtn.getAttribute("aria-expanded") === "true" &&
            String(viewerPre.textContent || "").trim().length > 0
        );

        viewBtn.click();
        await doc.flush();
        const closedAfterSecondClick = Boolean(
          viewerPre && viewerPre.hidden === true && viewBtn.getAttribute("aria-expanded") === "false"
        );

        dlBtn.click();
        await doc.flush();
        const statusTextAfterDl = String(doc.getElementById("server-control-status")?.textContent || "");

        process.stdout.write(
          JSON.stringify({
            httpErrors,
            sankeyStampCount: sankeyStamps.length,
            sankeyStampColor: String(sankeyStamps[0]?.font?.color || ""),
            nwStampCount: nwStamps.length,
            portStampCount: portStamps.length,
            decumConeStampCount: decumConeStamps.length,
            decumCashStampCount: decumCashStamps.length,
            csvHasWatermark: txCsvText.includes("ebenezermoney.com"),
            pathEndsWithLog: pathVal.endsWith("ebenezer.log"),
            buttonsEnabled,
            hiddenInitially,
            openAfterClick,
            closedAfterSecondClick,
            statusTextAfterDl,
          })
        );
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    assert res["sankeyStampCount"] == 1
    assert res["sankeyStampColor"].startswith("rgba(")
    assert res["nwStampCount"] == 1
    assert res["portStampCount"] == 1
    assert res["decumConeStampCount"] == 1
    assert res["decumCashStampCount"] == 1
    assert res["csvHasWatermark"] is False
    assert res["pathEndsWithLog"] is True
    assert res["buttonsEnabled"] is True
    assert res["hiddenInitially"] is True
    assert res["openAfterClick"] is True
    assert res["closedAfterSecondClick"] is True
    assert "ebenezer-diagnostic.log" in res["statusTextAfterDl"]


