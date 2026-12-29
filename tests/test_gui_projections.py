"""
GUI Tests for Projections Tab (Wealth Cones, Age-Free Lifecycle Stages, What-If Drawer,
CapEx CRUD, Beneficiary IRA, Welcome Wizard & Live Revision Sync).
"""

from pathlib import Path
import json
import time
from typing import Tuple
import urllib.request

import pytest

from tests._gui_dom_harness import (
    _run_node_gui_scenario,
    live_gui_server,
)
from ebenezer.finance.date_utils import eastern_today

__all__ = ["live_gui_server"]

pytestmark = pytest.mark.gui


def test_projections_wealth_cones_scale_haircut_and_capex_crud(
    live_gui_server: str, tmp_path: Path
):
    """
    Exercises interactive controls on `Projections`:
    1 + 2 cross-linked Plotly mosaic (`#decum-cone-chart`, `#decum-buckets-chart`, `#decum-cashflows-chart`,
    all with `showlegend: true`, non-stacked lines on Panel 2, `plotly_relayout` cross-linking),
    `#stage-headline-strip` (zero minor KPI cards), 4-column `table.scorecard-table`,
    `#projections-controls-toolbar` (`#retirement-basis-select`, `#haircut-select`, `[data-proj-scale]`,
    `Assumed Return ⓘ` `#proj-return-basis-popover`, jump link to `#app-tab-portfolios`, with `[data-proj-dollars]`
    and `#stage4-ss-cola-select` removed in favor of global Settings `#prof-dollars-mode`),
    `#btn-reset-stage-override`, Stage 3 SWR Matrix above collapsed `#sepp-accordion`, working-stage
    2-panel `#accum-dual-grid` (`#accum-wealth-cone-chart` with `Target FI` + `#accum-fi-hist-chart`),
    and Big Purchases accordion (`#capex-accordion`) + `#capex-edit-dialog`
    (Add, Edit, Pause/Resume, and safe confirmed Delete).
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        const checks = {};
        const curEtYr = Number(win.WC.fmt.todayIsoLocal().slice(0, 4));

        await goTab(doc, "projections");
        checks.noDuplicateMonteCarloCard = doc.querySelector('[data-widget-id="monte_carlo_cones"]') === null;
        checks.noMinorKpiCards = doc.querySelectorAll(".kpi-strip, .kpi-box, .kpi-card").length === 0;
        checks.headlineStripPresent = Boolean(doc.getElementById("stage-headline-strip"));
        checks.redundantControlsAbsent =
          doc.querySelector("[data-proj-dollars]") === null &&
          doc.getElementById("stage4-ss-cola-select") === null;
        const accumConeCall = doc.getElementById("accum-wealth-cone-chart")?.__plotlyCall;
        const accumHistEl = doc.getElementById("accum-fi-hist-chart");
        const accumHistCall = accumHistEl?.__plotlyCall;
        const accumTargetTrace = accumConeCall?.traces?.find((t) => String(t.name || "").startsWith("Target FI:"));
        checks.accumConeMountedOnWorkingStage =
          Boolean(accumConeCall) &&
          accumConeCall.yType === "log" &&
          Boolean(accumTargetTrace) &&
          accumTargetTrace.line?.dash === "dash";
        checks.accumDualHistMounted =
          Boolean(doc.getElementById("accum-dual-grid")) &&
          Boolean(
            (accumHistCall &&
              accumHistCall.firstType === "bar" &&
              Array.isArray(accumHistCall.layout?.annotations) &&
              accumHistCall.layout.annotations.filter((a) => a.name !== "eb_brand_stamp").length === 0 &&
              accumHistCall.layout.annotations.some((a) => a.name === "eb_brand_stamp" && a.text === "ebenezermoney.com")) ||
            accumHistEl?.querySelector("[data-already-fi]")
          );

        const coneEl = doc.getElementById("decum-cone-chart");
        const spendingEl = doc.getElementById("decum-spending-chart");
        const bucketsEl = doc.getElementById("decum-buckets-chart");
        const cashflowsEl = doc.getElementById("decum-cashflows-chart");
        const hhConeCall = coneEl?.__plotlyCall;
        const spendingCall = spendingEl?.__plotlyCall;
        const bucketsCall = bucketsEl?.__plotlyCall;
        const cashflowsCall = cashflowsEl?.__plotlyCall;

        checks.wealthConeMountedLogWithBands =
          Boolean(hhConeCall) &&
          hhConeCall.yType === "log" &&
          hhConeCall.layout?.showlegend === true &&
          hhConeCall.names.some((n) => n.includes("10th–90th")) &&
          hhConeCall.names.some((n) => n.includes("25th–75th")) &&
          !hhConeCall.names.some((n) => n.includes("90th pct (strong market)")) &&
          !accumConeCall?.names?.some((n) => n.includes("90th pct (strong market)")) &&
          hhConeCall.traces.find((t) => String(t.name || "").includes("10th–90th"))?.line?.width === 0 &&
          hhConeCall.traces.find((t) => String(t.name || "").includes("25th–75th"))?.line?.width === 0 &&
          hhConeCall.traces.find((t) => t.name === "90th pct upper")?.hovertemplate?.includes("90th pct:") &&
          hhConeCall.traces.find((t) => t.name === "75th pct upper")?.hovertemplate?.includes("75th pct:") &&
          !hhConeCall.names.some((n) => n.toLowerCase().includes("60/40"));
        const bigPurchRealTrace = spendingCall?.traces?.find((t) => t.name === "Big Purchases");
        const bigPurchRealCustomJson = JSON.stringify(bigPurchRealTrace?.customdata || []);
        checks.spendingBoxplotMountedDefaultTotalLinear =
          Boolean(spendingCall) &&
          spendingCall.firstType === "box" &&
          spendingCall.yType === "linear" &&
          spendingCall.layout?.yaxis?.rangemode === "tozero" &&
          spendingCall.layout?.showlegend === true &&
          (spendingCall.layout?.annotations || []).filter((a) => a.name !== "eb_brand_stamp").length === 0 &&
          (spendingCall.layout?.annotations || []).some((a) => a.name === "eb_brand_stamp" && a.text === "ebenezermoney.com") &&
          Array.isArray(spendingCall.traces?.[0]?.q1) &&
          spendingCall.traces[0].q1.length > 0 &&
          spendingCall.names.includes("Modeled Conversion Plan") &&
          spendingCall.names.includes("Big Purchases") &&
          bigPurchRealTrace?.mode === "markers" &&
          bigPurchRealTrace?.marker?.symbol === "diamond" &&
          bigPurchRealTrace?.showlegend === true &&
          Array.isArray(bigPurchRealTrace?.customdata) &&
          bigPurchRealTrace.customdata.length > 0 &&
          String(doc.getElementById("decum-spending-title")?.textContent || "").includes("Annual Retirement Spending") &&
          doc.querySelector('[data-spending-mode="total"]')?.getAttribute("aria-pressed") === "true" &&
          doc.querySelector('[data-spending-mode="investments"]')?.getAttribute("aria-pressed") === "false";
        checks.mosaicSecondaryPanelsRendered =
          Boolean(bucketsCall && bucketsCall.layout?.showlegend === true && bucketsCall.traces.every((t) => !t.stackgroup && !t.fill)) &&
          Boolean(cashflowsCall && cashflowsCall.layout?.showlegend === true && cashflowsCall.layout?.barmode === "group");

        coneEl.emitPlotly("plotly_relayout", { "xaxis.range": [2032, 2042] });
        await doc.flush();
        checks.mosaicRelayoutSynced =
          (spendingEl.__plotlyRelayouts || []).length > 0 &&
          (bucketsEl.__plotlyRelayouts || []).length > 0 &&
          (cashflowsEl.__plotlyRelayouts || []).length > 0;

        // Toggle `[data-cone-tax-mode="naive"]` -> mutates `#decum-cone-chart` with zero network requests, then restore `"optimal"`
        let coneToggleFetches = 0;
        fetchHook = async () => {
          coneToggleFetches += 1;
        };
        const optConeBtn = doc.querySelector('[data-cone-tax-mode="optimal"]');
        const naiveConeBtn = doc.querySelector('[data-cone-tax-mode="naive"]');
        const coneCallBeforeNaive = doc.getElementById("decum-cone-chart")?.__plotlyCall;
        const optLineBefore = coneCallBeforeNaive?.traces?.find((t) => t.name === "Modeled Conversion Plan");
        const naiveLineBefore = coneCallBeforeNaive?.traces?.find((t) => t.name === "No-Conversion Baseline");
        const logYaxisBefore = JSON.stringify({
          range: coneCallBeforeNaive?.layout?.yaxis?.range,
          tickvals: coneCallBeforeNaive?.layout?.yaxis?.tickvals,
          ticktext: coneCallBeforeNaive?.layout?.yaxis?.ticktext,
        });
        checks.coneTaxModeDefaultOptimal =
          optConeBtn?.getAttribute("aria-pressed") === "true" &&
          naiveConeBtn?.getAttribute("aria-pressed") === "false" &&
          Boolean(optLineBefore && !optLineBefore.line?.dash) &&
          Boolean(naiveLineBefore && naiveLineBefore.line?.dash === "dash") &&
          coneCallBeforeNaive?.names?.includes("After-Tax Heir Wealth");
        naiveConeBtn.click();
        await doc.flush();
        const coneCallNaive = doc.getElementById("decum-cone-chart")?.__plotlyCall;
        const optLineNaive = coneCallNaive?.traces?.find((t) => t.name === "Modeled Conversion Plan");
        const naiveLineNaive = coneCallNaive?.traces?.find((t) => t.name === "No-Conversion Baseline");
        const logYaxisNaive = JSON.stringify({
          range: coneCallNaive?.layout?.yaxis?.range,
          tickvals: coneCallNaive?.layout?.yaxis?.tickvals,
          ticktext: coneCallNaive?.layout?.yaxis?.ticktext,
        });
        checks.coneTaxModeToggledToNaiveZeroNetwork =
          coneToggleFetches === 0 &&
          naiveConeBtn?.getAttribute("aria-pressed") === "true" &&
          optConeBtn?.getAttribute("aria-pressed") === "false" &&
          Boolean(optLineNaive && optLineNaive.line?.dash === "dash") &&
          Boolean(naiveLineNaive && !naiveLineNaive.line?.dash) &&
          coneCallNaive?.names?.includes("Modeled Conversion Plan") &&
          coneCallNaive?.names?.includes("After-Tax Heir Wealth") &&
          coneCallNaive?.names?.includes("No-Conversion Baseline") &&
          logYaxisNaive === logYaxisBefore;
        // Also verify Linear scale y-axis range remains locked across Tax-Optimized <-> No-Conversion
        doc.querySelector('[data-proj-scale="linear"]').click();
        await doc.flush();
        const linRangeNaive = JSON.stringify(
          doc.getElementById("decum-cone-chart")?.__plotlyCall?.layout?.yaxis?.range
        );
        doc.querySelector('[data-cone-tax-mode="optimal"]').click();
        await doc.flush();
        const linRangeOpt = JSON.stringify(
          doc.getElementById("decum-cone-chart")?.__plotlyCall?.layout?.yaxis?.range
        );
        doc.querySelector('[data-proj-scale="log"]').click();
        await doc.flush();
        fetchHook = null;
        const depletedDynAxisProbe = win.WC.charts.buildCleanLogCurrencyAxis(100000, 2600000, {
          hasDepleted: true,
          floorDollars: win.WC.charts.resolveLogFloorDollars(2488261),
        });
        checks.coneTaxModeRestoredToOptimal =
          coneToggleFetches === 0 &&
          doc.querySelector('[data-cone-tax-mode="optimal"]')?.getAttribute("aria-pressed") === "true" &&
          doc.querySelector('[data-cone-tax-mode="naive"]')?.getAttribute("aria-pressed") === "false" &&
          linRangeOpt === linRangeNaive &&
          win.WC.charts.resolveLogFloorDollars(2488261) === 100000 &&
          win.WC.charts.resolveLogFloorDollars(1000000) === 100000 &&
          win.WC.charts.resolveLogFloorDollars(850000) === 10000 &&
          win.WC.charts.resolveLogFloorDollars(0) === 1000 &&
          depletedDynAxisProbe.ticktext.includes("≤$100k (Depleted)");

        // Toggle `[data-spending-mode="investments"]` -> mutates `#decum-spending-title` & `#decum-spending-chart` traces, then restore `"total"`
        const totalBoxMediansBefore = JSON.stringify(spendingCall?.traces?.[0]?.median || []);
        doc.querySelector('[data-spending-mode="investments"]').click();
        await doc.flush();
        const invSpendingCall = doc.getElementById("decum-spending-chart")?.__plotlyCall;
        checks.spendingModeToggledToInvestments =
          Boolean(invSpendingCall) &&
          invSpendingCall.firstType === "box" &&
          invSpendingCall.yType === "linear" &&
          String(doc.getElementById("decum-spending-title")?.textContent || "").includes("Annual Income From Investments") &&
          doc.querySelector('[data-spending-mode="investments"]')?.getAttribute("aria-pressed") === "true" &&
          JSON.stringify(invSpendingCall.traces?.[0]?.median || []) !== totalBoxMediansBefore;
        doc.querySelector('[data-spending-mode="total"]').click();
        await doc.flush();
        checks.spendingModeRestoredToTotal =
          String(doc.getElementById("decum-spending-title")?.textContent || "").includes("Annual Retirement Spending") &&
          doc.querySelector('[data-spending-mode="total"]')?.getAttribute("aria-pressed") === "true";

        // 4-column Scorecard Table (clean format, no cents or ++, includes Annual Retirement Spending & Annual Income From Investments)
        const scorecardTable = doc.querySelector("table.scorecard-table");
        const scorecardCols = scorecardTable ? scorecardTable.querySelectorAll("thead th").length : 0;
        const scorecardBodyRows = scorecardTable ? scorecardTable.querySelectorAll("tbody tr") : [];
        const everyRowHasFourCols =
          scorecardBodyRows.length >= 10 &&
          scorecardBodyRows.every((tr) => tr.querySelectorAll("th, td").length === 4);
        const scorecardText = scorecardTable ? scorecardTable.textContent : "";
        const togglePop = (btnId, popId) => {
          const b = doc.getElementById(btnId), p = doc.getElementById(popId);
          if (!b || !p) return false;
          b.click(); const o = p.hasAttribute("data-popover-open");
          b.click(); return o && !p.hasAttribute("data-popover-open");
        };
        const scPopText = doc.getElementById("scorecard-spending-popover")?.textContent || "";
        const fiPopText = doc.getElementById("fi-spending-breakdown-popover")?.textContent || "";
        checks.scorecardAndFiSpendingPopovers =
          togglePop("btn-scorecard-spending-info", "scorecard-spending-popover") &&
          togglePop("btn-fi-spending-info", "fi-spending-breakdown-popover") &&
          scPopText.includes("How Annual Retirement Spending Is Modeled") && scPopText.includes("Base retirement living") &&
          fiPopText.includes("How Time-to-FI Annual Spending Is Calculated") && fiPopText.includes("Modeled FI spending");

        // SORR scorecard coupling + baseline deltas + unfunded guard
        const sorrSel = doc.getElementById("sorr-shock-select");
        const sorrScenarios = win.WC.state.payload?.widgets?.decumulation_tax_projection?.sorr_scenarios?.scenarios || [];
        const baseSorr = sorrScenarios.find((s) => s.id === "none");
        const bearSorr = sorrScenarios.find((s) => s.id === "early_bear_2yr");
        let sorrScorecardCoupled = false, sorrUnfundedSafe = false;
        if (sorrSel && baseSorr && bearSorr) {
          sorrSel.value = "early_bear_2yr"; sorrSel.dispatchEvent(new MiniEvent("change")); await doc.flush();
          const bannerTxt = doc.querySelector(".sorr-active-banner")?.textContent || "";
          const scNoteTxt = doc.querySelector('[data-scorecard-sorr-note="true"]')?.textContent || "";
          const scTableTxtAfter = doc.querySelector("table.scorecard-table")?.textContent || "";
          const sorrCmpTxt = doc.querySelector('#projections-schedule-accordion [aria-label="Early retirement sequence risk scenarios"]')?.textContent || "";
          const expPp = Number(bearSorr.survival_rate_pct) - Number(baseSorr.survival_rate_pct);
          const expPpStr = Math.abs(expPp) < 0.05 ? "0.0 pp" : `${expPp > 0 ? "+" : "-"}${Math.abs(expPp).toFixed(1)} pp`;
          const expMedDeltaStr = win.WC.fmt.signedCurrency(Math.round(Number(bearSorr.median_terminal_wealth)) - Math.round(Number(baseSorr.median_terminal_wealth)));
          sorrScorecardCoupled =
            bannerTxt.includes("vs. Baseline:") && bannerTxt.includes(expPpStr) && bannerTxt.includes(expMedDeltaStr) &&
            scNoteTxt.includes("Sequence shock active:") &&
            scTableTxtAfter.includes(`(baseline ${win.WC.fmt.pct(baseSorr.survival_rate_pct, 1)})`) &&
            scTableTxtAfter.includes(`Shock MC 50th: ${win.WC.fmt.currency(bearSorr.median_terminal_wealth)} (baseline ${win.WC.fmt.currency(baseSorr.median_terminal_wealth)})`) &&
            sorrCmpTxt.includes("vs. Baseline") && sorrCmpTxt.includes(expPpStr);
          const origScenarios = win.WC.state.payload.widgets.decumulation_tax_projection.sorr_scenarios.scenarios;
          win.WC.state.payload.widgets.decumulation_tax_projection.sorr_scenarios.scenarios = [];
          win.WC.projections.rerenderProjectionsTab(); await doc.flush();
          const scUnfundedHtml = doc.querySelector('[data-widget-id="decumulation_tax_projection"]')?.innerHTML || "";
          sorrUnfundedSafe = !scUnfundedHtml.includes("NaN") && !scUnfundedHtml.includes("undefined");
          win.WC.state.payload.widgets.decumulation_tax_projection.sorr_scenarios.scenarios = origScenarios;
          sorrSel.value = "none"; sorrSel.dispatchEvent(new MiniEvent("change")); await doc.flush();
        }
        checks.sorrScorecardCoupledAndUnfundedSafe = sorrScorecardCoupled && sorrUnfundedSafe;

        checks.scorecardFourColumnsClean =
          scorecardCols === 4 && everyRowHasFourCols &&
          scorecardText.includes("Annual Retirement Spending") && scorecardText.includes("Annual Income From Investments") &&
          scorecardText.includes("Ending Gross Wealth") && !scorecardText.includes("Funded (baseline)") &&
          !scorecardText.includes("++") && !/\$\d+\.\d{2}/.test(scorecardText);

        // Assumed Return Provenance Popover, Zero-Guarantee Warning & Strategy Jump Link
        const lcStage1Text = doc.querySelector('[data-widget-id="lifecycle_telemetry"]').textContent;
        checks.stage1OmitsSwrReadinessTable = !lcStage1Text.includes("Safe Withdrawal Rate Readiness Table");

        const stagePopoverBtn = doc.getElementById("btn-lifecycle-stage-info");
        const stagePopover = doc.getElementById("lifecycle-stage-popover");
        const stagePopText = stagePopover ? stagePopover.textContent : "";
        checks.lifecycleStageInfoPopoverPresent =
          Boolean(stagePopoverBtn && stagePopover) &&
          stagePopText.includes("How Life Stages Work") &&
          stagePopText.includes("Top card vs. lifetime charts below:") &&
          stagePopover.querySelectorAll("[data-open-guides-track]").length === 3;

        const returnPopoverBtn = doc.querySelector('button[popovertarget="proj-return-basis-popover"]');
        const returnPopover = doc.getElementById("proj-return-basis-popover");
        const popText = returnPopover ? returnPopover.textContent : "";
        const optGoalPopText = doc.getElementById("proj-optimization-goal-popover")?.textContent || "";
        checks.optGoalPopoverToggles = togglePop("btn-proj-optimization-goal-info", "proj-optimization-goal-popover");
        checks.optGoalPopoverExplainsThreeModes =
          optGoalPopText.includes("How the Three Tax Modeling Objectives Differ") &&
          optGoalPopText.includes("mix of pre-tax and Roth") && optGoalPopText.includes("zero pre-tax IRA debt");
        checks.assumedReturnPopoverPresent = Boolean(returnPopoverBtn && returnPopover);
        checks.assumedReturnProvenance =
          popText.includes("Working years:") && popText.includes("Target Portfolio Strategy") &&
          popText.includes("Retirement years:") && popText.includes("Classic 60/40");
        checks.assumedReturnZeroGuaranteeCaveat = popText.includes("Historical averages do not guarantee future returns");

        async function setStageView(stageVal) {
          await appFetch("/api/profile", { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ stage_override: stageVal }) });
          await win.WC.api.refreshDashboard({ resetDirtyForms: true }); await doc.flush();
        }

        // Stage 2 displays Safe Withdrawal Rate Readiness Table with Retirement Basis provenance + Fixed Real | Flexible toggle
        await setStageView(2);
        const lcStage2 = doc.querySelector('[data-widget-id="lifecycle_telemetry"]');
        const stage2Prov = lcStage2?.querySelector('[data-provenance="stage2-swr"]');
        const profDefaultPol = String(win.WC.state.payload?.user_profile?.spending_policy || "fixed").toLowerCase() === "dynamic" ? "dynamic" : "fixed";
        const stage2DefaultPressed = lcStage2?.querySelector(`[data-swr-matrix-policy="${profDefaultPol}"]`)?.getAttribute("aria-pressed");
        const otherSwrPol = profDefaultPol === "dynamic" ? "fixed" : "dynamic";
        const stage2TableHtmlBeforeToggle = lcStage2?.querySelector('[data-stage-calculator="stage2-swr-matrix"] tbody')?.innerHTML || "";
        lcStage2.querySelector(`[data-swr-matrix-policy="${otherSwrPol}"]`).click();
        await doc.flush();
        const stage2AfterPolToggle = doc.querySelector('[data-stage-calculator="stage2-swr-matrix"]');
        const stage2ProvAfterPolToggle = stage2AfterPolToggle?.querySelector('[data-provenance="stage2-swr"]')?.textContent || "";
        checks.stage2SwrPolicyToggleWorks =
          stage2DefaultPressed === "true" &&
          stage2AfterPolToggle?.querySelector(`[data-swr-matrix-policy="${otherSwrPol}"]`)?.getAttribute("aria-pressed") === "true" &&
          (otherSwrPol === "dynamic" ? stage2ProvAfterPolToggle.includes("Flexible (") : stage2ProvAfterPolToggle.includes("Fixed real")) &&
          (stage2AfterPolToggle?.querySelector("tbody")?.innerHTML || "") !== stage2TableHtmlBeforeToggle;
        stage2AfterPolToggle.querySelector(`[data-swr-matrix-policy="${profDefaultPol}"]`).click();
        await doc.flush();
        const lcStage2Restored = doc.querySelector('[data-widget-id="lifecycle_telemetry"]');
        const stage2ProvRestored = lcStage2Restored?.querySelector('[data-provenance="stage2-swr"]');
        checks.stage2ShowsSwrReadinessWithProvenance =
          Boolean(lcStage2Restored && lcStage2Restored.textContent.includes("Safe Withdrawal Rate Readiness Table")) &&
          Boolean(stage2ProvRestored && stage2ProvRestored.textContent.includes("Classic 60/40") && stage2ProvRestored.textContent.includes("nominal") && stage2ProvRestored.textContent.includes("real") && stage2ProvRestored.textContent.includes("σ"));

        // Exercise stateless #retirement-basis-select & #optimization-goal-select + Save to profile + Reset
        const scorecardInitTxt = doc.querySelector("table.scorecard-table")?.textContent || "";
        checks.scorecardShowsRetireeAndHeirUtilities =
          scorecardInitTxt.includes("Ending Spendable Value (During Your Lifetime)") &&
          scorecardInitTxt.includes("Ending After-Tax Wealth to Heirs") &&
          scorecardInitTxt.includes("Lifetime Taxes + Healthcare Cost");

        const beforeBasisHtml = doc.querySelector('[data-widget-id="decumulation_tax_projection"]').innerHTML;
        const retBasisSel = doc.getElementById("retirement-basis-select");
        const optGoalSel = doc.getElementById("optimization-goal-select");
        checks.retirementBasisDefaultAuto =
          retBasisSel?.value === "auto" &&
          optGoalSel?.value === "heirs" &&
          doc.getElementById("projections-override-bar") === null;

        retBasisSel.value = "permanent_portfolio";
        retBasisSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const optGoalAfterBasis = doc.getElementById("optimization-goal-select");
        optGoalAfterBasis.value = "roth_bequest";
        optGoalAfterBasis.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        const profDuringStateless = await (await appFetch("/api/profile")).json();
        const stage2ProvAfterBasis = doc.querySelector('[data-provenance="stage2-swr"]');
        const popAfterBasis = doc.getElementById("proj-return-basis-popover");
        const ovrBar = doc.getElementById("projections-override-bar");
        checks.statelessOverrideMutatesWithoutDbWrite =
          profDuringStateless.retirement_return_basis === "auto" &&
          profDuringStateless.optimization_goal === "heirs" &&
          Boolean(ovrBar && ovrBar.textContent.includes("Temporary test — saved profile unchanged")) &&
          doc.getElementById("btn-proj-override-reset") !== null &&
          doc.getElementById("btn-proj-override-save") !== null &&
          doc.querySelector('[data-widget-id="decumulation_tax_projection"]').innerHTML !== beforeBasisHtml &&
          Boolean(stage2ProvAfterBasis && stage2ProvAfterBasis.textContent.includes("Permanent Portfolio")) &&
          Boolean(
            popAfterBasis &&
              popAfterBasis.textContent.includes("Permanent Portfolio") &&
              popAfterBasis.textContent.includes("Tax-Free Roth Bequest") &&
              popAfterBasis.textContent.includes("Save to profile")
          );

        // Click Save to profile and verify persistence + override bar dismissal
        doc.getElementById("btn-proj-override-save").click();
        await doc.flush();
        const profAfterSaveBtn = await (await appFetch("/api/profile")).json();
        checks.retirementBasisPersistedAndMutated =
          profAfterSaveBtn.retirement_return_basis === "permanent_portfolio" &&
          profAfterSaveBtn.optimization_goal === "roth_bequest" &&
          doc.getElementById("projections-override-bar") === null;

        // Reset #retirement-basis-select back to auto, #optimization-goal-select back to heirs, and persist
        doc.getElementById("retirement-basis-select").value = "auto";
        doc.getElementById("retirement-basis-select").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("optimization-goal-select").value = "heirs";
        doc.getElementById("optimization-goal-select").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("btn-proj-override-save").click();
        await doc.flush();
        await setStageView(0);

        const jumpBtn = doc.querySelector('[data-action="jump-to-strategy-backtest"]');
        checks.jumpToStrategyBtnPresent = Boolean(jumpBtn);
        if (jumpBtn) {
          jumpBtn.click();
          await doc.flush();
        }
        checks.jumpedToPortfoliosTab =
          doc.getElementById("app-tab-portfolios")?.getAttribute("aria-selected") === "true";

        await goTab(doc, "projections");

        doc.querySelector('[data-proj-scale="linear"]').click();
        await doc.flush();
        const accumConeLinear = doc.getElementById("accum-wealth-cone-chart")?.__plotlyCall;
        const accumTargetLinear = accumConeLinear?.traces?.find((t) => String(t.name || "").startsWith("Target FI:"));
        const accumLinYRange = accumConeLinear?.layout?.yaxis?.range || [0, 0];
        const accumMaxTarget = accumTargetLinear ? Math.max(...accumTargetLinear.y.map(Number)) : 0;
        checks.projectionsConeToggledLinear =
          doc.getElementById("decum-cone-chart")?.__plotlyCall?.yType === "linear" &&
          accumConeLinear?.yType === "linear" &&
          (accumMaxTarget === 0 || accumLinYRange[1] >= accumMaxTarget);
        doc.querySelector('[data-proj-scale="log"]').click();
        await doc.flush();

        // Switch global Settings #prof-dollars-mode to nominal and verify Stage 1, Stage 4, Stage 5 & decumulation
        await goTab(doc, "settings");
        const profDollarsSel = doc.getElementById("prof-dollars-mode");
        profDollarsSel.value = "nominal";
        profDollarsSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        await goTab(doc, "projections");
        const scorecardHeadingNom =
          doc.querySelector("table.scorecard-table")?.closest(".sub-card-section")?.querySelector("h3")?.textContent || "";
        const accumConeNom = doc.getElementById("accum-wealth-cone-chart")?.__plotlyCall;
        const accumTargetNom = accumConeNom?.traces?.find((t) => String(t.name || "").startsWith("Target FI:"));
        const accumTargetRising =
          !accumTargetNom ||
          accumTargetNom.y.length < 2 ||
          Number(accumTargetNom.y[accumTargetNom.y.length - 1]) >= Number(accumTargetNom.y[0]);
        const narrowAxisProbe = win.WC.charts.buildCleanLogCurrencyAxis(1900000, 5000000, { hasDepleted: false });
        const narrowAxisSpan = narrowAxisProbe.range[1] - narrowAxisProbe.range[0];
        checks.tightLogAxisForNarrowMillionSpan =
          narrowAxisSpan > 0.35 &&
          narrowAxisSpan < 0.75 &&
          narrowAxisProbe.ticktext.includes("$2M") &&
          narrowAxisProbe.ticktext.includes("$3M") &&
          narrowAxisProbe.ticktext.includes("$5M");
        const nomSpendingTrace = doc.getElementById("decum-spending-chart")?.__plotlyCall?.traces?.find(
          (t) => t.name === "Big Purchases"
        );
        checks.dollarsModeToggledNominal =
          !doc.getElementById("decum-cone-chart")?.__plotlyCall?.layout?.title &&
          !accumConeNom?.layout?.title &&
          Boolean(nomSpendingTrace) &&
          JSON.stringify(nomSpendingTrace?.customdata || []) !== bigPurchRealCustomJson &&
          String(doc.getElementById("decum-cone-title")?.textContent || "").includes("Future Nominal $") &&
          String(doc.getElementById("accum-cone-title")?.textContent || "").includes("Future Nominal $") &&
          accumTargetRising &&
          scorecardHeadingNom.includes("Future Nominal $");

        await setStageView(4);
        const s4NomHtml = doc.querySelector('[data-stage-calculator="stage4-ss-claiming"]')?.innerHTML || "";
        await setStageView(5);
        const s5NomHtml = doc.querySelector('[data-stage-calculator="stage5-rmd-schedule"]')?.innerHTML || "";
        checks.stage4And5NominalSynced =
          s4NomHtml.includes("Future Nominal $") &&
          s5NomHtml.includes("Future Nominal $") &&
          s5NomHtml.includes("(Nominal $)");

        await setStageView(0);
        await goTab(doc, "settings");
        const profDollarsReset = doc.getElementById("prof-dollars-mode");
        profDollarsReset.value = "real";
        profDollarsReset.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        await goTab(doc, "projections");

        // Stage 3 SWR Matrix precedes collapsed #sepp-accordion
        await setStageView(3);
        const gridHtmlStage3 = doc.getElementById("dashboard-grid").innerHTML;
        checks.stage3SwrAboveCollapsedSepp =
          gridHtmlStage3.indexOf('data-stage-calculator="stage3-swr-matrix"') < gridHtmlStage3.indexOf('id="sepp-accordion"') &&
          !doc.getElementById("sepp-accordion").open;

        await goTab(doc, "settings");
        const profStageSel = doc.getElementById("prof-stage-override");
        profStageSel.value = "4";
        profStageSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        await goTab(doc, "projections");
        doc.getElementById("btn-reset-stage-override").click();
        await doc.flush();
        checks.stageResetCleared = !doc.querySelector('[data-widget-id="lifecycle_telemetry"]').textContent.includes("Manual stage view");

        const beforeHaircutHtml = doc.querySelector('[data-widget-id="decumulation_tax_projection"]').innerHTML;
        const hcSel = doc.getElementById("haircut-select");
        hcSel.value = "-2%";
        hcSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const profDuringHaircut = await (await appFetch("/api/profile")).json();
        checks.haircutMutated =
          doc.querySelector('[data-widget-id="decumulation_tax_projection"]').innerHTML !== beforeHaircutHtml &&
          profDuringHaircut.return_haircut === "0%" &&
          doc.getElementById("projections-override-bar") !== null &&
          doc.getElementById("btn-proj-override-reset") !== null &&
          doc.getElementById("btn-proj-override-save") === null;
        const updatedPop = doc.getElementById("proj-return-basis-popover");
        checks.haircutShownInPopover = Boolean(
          updatedPop && updatedPop.textContent.includes("-2%/yr return stress")
        );
        doc.getElementById("btn-proj-override-reset").click();
        await doc.flush();
        checks.haircutResetRestoredCleanly =
          doc.getElementById("haircut-select")?.value === "0%" &&
          doc.getElementById("projections-override-bar") === null;

        // Verify 2026 FPL ($15,960 / $21,640), Medicare base ($2,434.80), IRMAA ($1,148 / $6,936), $49,000 MFJ 401(k), and $8,750 HSA Family in tax assumptions panel
        const taxAssumptionsTxt = doc.querySelector(".tax-assumptions-panel")?.textContent || "";
        checks.taxAssumptionsStatutoryParity =
          ["$15,960", "$21,640", "$2,434.80", "$1,148", "$6,936", "$49,000", "$8,750"].every((t) => taxAssumptionsTxt.includes(t));

        // Big Purchases accordion + #capex-edit-dialog (`[data-close-dialog]`, Add, Edit, Pause, Delete from dialog & row)
        const capexAcc = doc.getElementById("capex-accordion");
        capexAcc.querySelector("summary").click(); await doc.flush();
        doc.getElementById("btn-open-add-capex").click(); await doc.flush();
        checks.capexDialogOpened = doc.getElementById("capex-edit-dialog").open === true;
        doc.querySelector('#capex-edit-dialog [data-close-dialog]').click(); await doc.flush();
        checks.capexDialogClosedViaBtn = doc.getElementById("capex-edit-dialog").open === false;
        doc.getElementById("btn-open-add-capex").click(); await doc.flush();
        doc.getElementById("capex-edit-name").value = "Solar Battery Upgrade";
        doc.getElementById("capex-edit-origin").value = "planned_future";
        doc.getElementById("capex-edit-cost").value = "-30000";
        doc.getElementById("capex-edit-target-date").value = `${curEtYr + 3}-07-01`;
        doc.getElementById("capex-edit-recurrence").value = "15";
        doc.getElementById("capex-edit-ongoing-delta").value = "-600";
        submitFormElement(doc.getElementById("capex-edit-form")); await doc.flush();
        const capexSecTxtAfterAdd = doc.querySelector('[data-widget-id="capex_register"]').textContent;
        const capexMetaTxtAfterAdd = doc.querySelector("#capex-accordion .capex-summary-meta")?.textContent || "";
        checks.capexAdded = capexSecTxtAfterAdd.includes("Solar Battery Upgrade");
        // Future start_year (+3 yrs) item's ongoing_annual_spend_delta (-$600) is NOT counted in active `.capex-summary-meta`
        checks.capexFutureOngoingDeltaExcluded = !capexMetaTxtAfterAdd.includes("ongoing");

        const solarRow = doc.querySelectorAll('[data-widget-id="capex_register"] tbody tr').find((tr) => tr.textContent.includes("Solar Battery Upgrade"));
        const capexId = solarRow.querySelector("[data-edit-capex]").getAttribute("data-edit-capex");
        doc.querySelector(`[data-edit-capex="${capexId}"]`).click(); await doc.flush();
        doc.getElementById("capex-edit-notes").value = "Backup battery notes";
        submitFormElement(doc.getElementById("capex-edit-form")); await doc.flush();
        doc.querySelector(`[data-toggle-capex-retired="${capexId}"]`).click(); await doc.flush();
        checks.capexPaused = doc.querySelector('[data-widget-id="capex_register"]').textContent.includes("Paused");
        doc.querySelector(`[data-toggle-capex-retired="${capexId}"]`).click(); await doc.flush();

        // Delete from `#capex-edit-dialog` (`#btn-delete-capex-from-dialog` -> Cancel preserves -> Confirm deletes)
        doc.querySelector(`[data-edit-capex="${capexId}"]`).click(); await doc.flush();
        doc.getElementById("btn-delete-capex-from-dialog").click(); await new Promise((r) => setTimeout(r, 10));
        doc.getElementById("btn-cancel-confirm-delete").click(); await doc.flush();
        checks.capexCancelDeleteFromDialogPreserved = doc.querySelector('[data-widget-id="capex_register"]').textContent.includes("Solar Battery Upgrade");
        doc.getElementById("btn-delete-capex-from-dialog").click(); await new Promise((r) => setTimeout(r, 10));
        doc.getElementById("btn-confirm-delete-entity").click(); await doc.flush();
        checks.capexDeletedFromDialog = doc.getElementById("capex-edit-dialog").open === false &&
          !doc.querySelector('[data-widget-id="capex_register"]').textContent.includes("Solar Battery Upgrade");

        // Also verify row `[data-delete-capex]` delete button cleanly
        doc.getElementById("btn-open-add-capex").click(); await doc.flush();
        doc.getElementById("capex-edit-name").value = "Temp Patio Awning";
        doc.getElementById("capex-edit-origin").value = "planned_future";
        doc.getElementById("capex-edit-cost").value = "-4000";
        doc.getElementById("capex-edit-target-date").value = `${curEtYr + 2}-07-01`;
        submitFormElement(doc.getElementById("capex-edit-form")); await doc.flush();
        const awningRow = doc.querySelectorAll('[data-widget-id="capex_register"] tbody tr').find((tr) => tr.textContent.includes("Temp Patio Awning"));
        const awningId = awningRow.querySelector("[data-delete-capex]").getAttribute("data-delete-capex");
        doc.querySelector(`[data-delete-capex="${awningId}"]`).click(); await new Promise((r) => setTimeout(r, 10));
        doc.getElementById("btn-confirm-delete-entity").click(); await doc.flush();
        checks.capexDeleted = !doc.querySelector('[data-widget-id="capex_register"]').textContent.includes("Temp Patio Awning");

        // Verify Breakeven r₀ inline readout + #breakeven-r0-popover across Stages 1..5 and guide link navigation
        await setStageView(1);
        checks.breakevenAbsentInStage1 =
          doc.getElementById("breakeven-r0-popover") === null &&
          !(doc.getElementById("stage-headline-strip")?.textContent || "").includes("Breakeven r₀:");

        let stages2To5BreakevenOk = true;
        let stage3BreakevenAtEol = false;
        let breakevenProvenanceOk = true;
        for (const st of [2, 3, 4, 5]) {
          await setStageView(st);
          const stripTxt = doc.getElementById("stage-headline-strip")?.textContent || "";
          const popEl = doc.getElementById("breakeven-r0-popover");
          const popTxt = popEl?.textContent || "";
          if (st === 3) {
            const convIdx = stripTxt.indexOf("Conv. room:");
            const r0Idx = stripTxt.indexOf("Breakeven r₀:");
            stage3BreakevenAtEol = convIdx >= 0 && r0Idx > convIdx;
          }
          if (
            !popTxt.includes("nominal at") ||
            !popTxt.includes("inflation") ||
            (!popTxt.includes("Fixed real") && !popTxt.includes("Flexible ("))
          ) {
            breakevenProvenanceOk = false;
          }
          if (
            !stripTxt.includes("Breakeven r₀:") ||
            !stripTxt.includes("vs. 95% hurdle:") ||
            !popEl ||
            !popTxt.includes("Margin vs. 95% hurdle:") ||
            !popTxt.includes("TIPS ladder")
          ) {
            stages2To5BreakevenOk = false;
          }
        }
        checks.breakevenRenderedInStages2To5 = stages2To5BreakevenOk;
        checks.stage3BreakevenPlacedAtEol = stage3BreakevenAtEol;
        checks.breakevenPopoverShowsNominalAndPolicyProvenance = breakevenProvenanceOk;

        const r0Btn = doc.querySelector('button[popovertarget="breakeven-r0-popover"]');
        r0Btn.click();
        await doc.flush();
        const r0PopBefore = doc.getElementById("breakeven-r0-popover");
        checks.breakevenPopoverOpened = Boolean(
          r0PopBefore && r0PopBefore.hasAttribute("data-popover-open")
        );
        const r0GuideBtn = doc.querySelector(
          '#breakeven-r0-popover [data-open-guide="why-volatility-hurts-withdrawals-stocks-vs-tips"]'
        );
        r0GuideBtn.click();
        await doc.flush();
        const guidesPanelAfterR0 = doc.getElementById("guides-panel");
        checks.breakevenGuideLinkOpenedTipsGuide =
          Boolean(guidesPanelAfterR0 && !guidesPanelAfterR0.hidden) &&
          !r0PopBefore.hasAttribute("data-popover-open") &&
          guidesPanelAfterR0.textContent.includes("TIPS");

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )

    assert res["httpErrors"] == []
    for k, val in res["checks"].items():
        assert val is True, f"Check {k!r} failed: got {val!r}"


def test_expired_capex_zero_accounts_depletion_floor_and_demo_reload(
    live_gui_server: str, tmp_path: Path
):
    """
    Exercises expired big purchase (`—` annual impact), deleting all accounts via `#account-add-dialog`
    + `#confirm-delete-dialog` to reach the zero-accounts empty state, log-scale Ebenezer Money depletion
    floor labels (`≤$1k (Depleted)` and `$0 (Depleted)`), and `[data-load-demo="true"]` reload.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        const checks = {};
        const curEtYr = Number(win.WC.fmt.todayIsoLocal().slice(0, 4));

        await appFetch("/api/profile", {
          method: "PATCH", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ birth_year: curEtYr - 57, retirement_spend_mode: "planned_budget", planned_retirement_spend: 90000 })
        });
        const pastEndYear = curEtYr - 2;
        await appFetch("/api/capex", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Expired Leasehold Equipment", origin_type: "pre_existing_asset", cost: -50000, start_year: pastEndYear - 10, end_year: pastEndYear, recurrence_years: 10, ongoing_annual_spend_delta: 0 })
        });
        doc.getElementById("btn-refresh-now").click(); await doc.flush();
        await goTab(doc, "projections");
        const expRow = doc.querySelectorAll('[data-widget-id="capex_register"] tbody tr').find((tr) => tr.textContent.includes("Expired Leasehold Equipment"));
        checks.expiredCapexZeroAmort = expRow.querySelectorAll("td")[4].textContent.trim() === "—";

        // Delete all accounts via `#account-add-dialog` -> `#btn-delete-account-from-dialog` -> `#confirm-delete-dialog`
        await goTab(doc, "accounts");
        const showClosed = doc.getElementById("show-closed-accounts-toggle");
        if (showClosed) { showClosed.checked = true; showClosed.dispatchEvent(new MiniEvent("change")); await doc.flush(); }
        while (true) {
          const editBtn = doc.querySelector("[data-edit-account]");
          if (!editBtn) break;
          editBtn.click(); await doc.flush();
          doc.getElementById("btn-delete-account-from-dialog").click(); await new Promise((r) => setTimeout(r, 10));
          doc.getElementById("btn-confirm-delete-entity").click(); await doc.flush();
        }
        checks.emptyAccountsRendered = doc.querySelector('[aria-label="Unified Accounts List"]').textContent.includes("No accounts registered yet");

        // Verify log-scale Ebenezer Money depletion floor label ("≤$1k (Depleted)") & hover ("$0 (Depleted)") when wealth hits $0
        await goTab(doc, "projections");
        const depletedCone = doc.getElementById("decum-cone-chart")?.__plotlyCall;
        checks.depletedLogConeFloorLabel = (depletedCone?.layout?.yaxis?.ticktext || []).includes("≤$1k (Depleted)") && (depletedCone?.traces?.[1]?.customdata || []).includes("$0 (Depleted)");

        await goTab(doc, "overview");
        doc.querySelector('button[data-load-demo="true"]').click(); await doc.flush();
        const overviewSampleDlg = doc.getElementById("sample-picker-dialog");
        const openedFromEmptyState = overviewSampleDlg.open === true && overviewSampleDlg.querySelectorAll("[data-select-sample]").length === 6;
        overviewSampleDlg.querySelector('[data-select-sample="demo_data"]').click(); await doc.flush();
        checks.demoReloaded = openedFromEmptyState && doc.getElementById("ui-notice-banner").textContent.includes("Opened Demo: Mid-Career Family data file") && doc.getElementById("app-bar-datafile-select").value === "demo_household";

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )

    assert res["httpErrors"] == []
    for k, val in res["checks"].items():
        assert val is True, f"Check {k!r} failed: got {val!r}"


def test_beneficiary_ira_account_dialog_and_projections_schedule_wiring(
    live_gui_server: str, tmp_path: Path
):
    """
    End-to-end rendered DOM test for Beneficiary (Inherited) IRA controls:
    1. `#acct-inherited-section` hides for non-IRA types and reveals for `traditional` / `roth`.
    2. `roth` disables `ten_year_annual_rmd` (`ten_year_no_annual` default), switching to
       `traditional` automatically defaults `#acct-add-inherited-rule` to `ten_year_annual_rmd`,
       typing `inherited_death_year` auto-fills `inherited_final_year = death + 10`, and
       `lifetime_stretch` reveals `#acct-add-inherited-recalc-spouse` while hiding final year.
    3. Creating an Inherited Traditional IRA under `ten_year_no_annual` with an `rmd` register
       withdrawal surfaces the mismatch accounting prompt on both `Accounts` and `Projections`
       with 1-click `[data-edit-account]` rule update to `ten_year_annual_rmd`.
    4. `Projections` renders `#beneficiary-rmd-accordion`, plots `Beneficiary IRAs` on Panel 3,
       splits Panel 4 into `Beneficiary Required RMDs` (with Year-0 YTD RMD hover clarity and
       positive annual RMD bars in years 1-9) + `Extra Beneficiary Withdrawals` alongside
       `Personal Required RMDs`, and emits zero forbidden jargon.
    """
    cur_yr = eastern_today().year
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const {{ doc, win, httpErrors }} = await bootAppPage();
        const curYr = {cur_yr};
        const checks = {{}};
        await goTab(doc, "accounts");

        // 1. Verify conditional visibility and safe defaults inside #account-add-dialog
        doc.querySelector('[data-open-dialog="account-add-dialog"]').click();
        await doc.flush();
        checks.inhHiddenForChecking = doc.getElementById("acct-inherited-section").hidden === true;

        doc.getElementById("acct-add-type").value = "roth";
        doc.getElementById("acct-add-type").dispatchEvent(new MiniEvent("change"));
        checks.inhVisibleForRoth = doc.getElementById("acct-inherited-section").hidden === false;
        const annualOpt = doc.querySelector('#acct-add-inherited-rule option[value="ten_year_annual_rmd"]');
        checks.annualRmdDisabledForRoth = Boolean(annualOpt && annualOpt.disabled === true);
        checks.rothDefaultsToNoAnnual =
          doc.getElementById("acct-add-inherited-rule").value === "ten_year_no_annual";

        doc.getElementById("acct-add-type").value = "traditional";
        doc.getElementById("acct-add-type").dispatchEvent(new MiniEvent("change"));
        checks.annualRmdEnabledForTrad = Boolean(annualOpt && annualOpt.disabled === false);
        checks.tradDefaultsToAnnualRmd =
          doc.getElementById("acct-add-inherited-rule").value === "ten_year_annual_rmd";
        checks.inhFieldsHiddenUntilChecked = doc.getElementById("acct-inherited-fields-wrap").hidden === true;

        doc.getElementById("acct-add-is-inherited").checked = true;
        doc.getElementById("acct-add-is-inherited").dispatchEvent(new MiniEvent("change"));
        checks.inhFieldsShownWhenChecked = doc.getElementById("acct-inherited-fields-wrap").hidden === false;
        checks.infoPopoverButtonPresent = Boolean(doc.getElementById("btn-inherited-rule-info"));
        checks.annualRmdShowsDivisorAndFinalYrByDefault =
          doc.getElementById("acct-add-inherited-divisor-wrap").hidden === false &&
          doc.getElementById("acct-add-inherited-final-year-wrap").hidden === false;

        // Typing death year auto-fills final year = death + 10 when not manually edited
        doc.getElementById("acct-add-inherited-death-year").value = String(curYr - 2);
        doc.getElementById("acct-add-inherited-death-year").dispatchEvent(new MiniEvent("input"));
        checks.deathYearAutoFillsFinalYear =
          doc.getElementById("acct-add-inherited-final-year").value === String(curYr + 8);

        // Switch to lifetime_stretch -> spouse recalc visible, final year hidden
        doc.getElementById("acct-add-inherited-rule").value = "lifetime_stretch";
        doc.getElementById("acct-add-inherited-rule").dispatchEvent(new MiniEvent("change"));
        checks.stretchShowsRecalcHidesFinalYr =
          doc.getElementById("acct-add-inherited-recalc-wrap").hidden === false &&
          doc.getElementById("acct-add-inherited-final-year-wrap").hidden === true;

        // Deliberately save under ten_year_no_annual first to verify mismatch hygiene prompt
        doc.getElementById("acct-add-inherited-rule").value = "ten_year_no_annual";
        doc.getElementById("acct-add-inherited-rule").dispatchEvent(new MiniEvent("change"));
        checks.noAnnualRuleHintWarnsTrad = doc
          .getElementById("acct-inherited-rule-hint")
          .textContent.includes("No annual RMD in years 1–9");

        doc.getElementById("acct-add-name").value = "Inherited Trad GUI Test";
        doc.getElementById("acct-add-owner").value = "person_1";
        doc.getElementById("acct-add-inherited-final-year").value = String(curYr + 8);
        submitFormElement(doc.querySelector(".inline-add-account-form"));
        await doc.flush();

        const acctsAfterCreate = await (await appFetch("/api/accounts")).json();
        const benAcct = acctsAfterCreate.find((a) => a.name === "Inherited Trad GUI Test");
        checks.benAcctCreatedNoAnnual = Boolean(
          benAcct && benAcct.is_inherited === true && benAcct.inherited_rule === "ten_year_no_annual"
        );

        // Fund Beneficiary IRA with $240,000 prior-year Dec balance + $15,000 YTD RMD withdrawal
        await appFetch("/api/transactions", {{
          method: "POST", headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ account_id: benAcct.id, tx_type: "cash_in", posted_date: `${{curYr - 1}}-12-15`, payee: "Inherited IRA Opening", amount: 240000, category: "transfer" }}),
        }});
        await appFetch("/api/transactions", {{
          method: "POST", headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ account_id: benAcct.id, tx_type: "cash_out", posted_date: `${{curYr}}-01-10`, payee: "Annual Inherited RMD", amount: 15000, category: "rmd" }}),
        }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }}); await doc.flush();
        checks.accountsMismatchBannerRendered = Boolean(doc.querySelector('[data-accounting-prompt="beneficiary-rmd-rule-mismatch"]'));

        // 2. Navigate to Projections -> verify mismatch banner auto-opens accordion & 1-click Edit fixes rule
        await goTab(doc, "projections");
        const benAccBeforeFix = doc.getElementById("beneficiary-rmd-accordion");
        const projMismatchBanner = doc.querySelector('[data-accounting-prompt="beneficiary-no-annual-rmd"]');
        checks.projMismatchBannerAutoOpened = Boolean(benAccBeforeFix && benAccBeforeFix.open === true && projMismatchBanner);
        const editRuleBtn = projMismatchBanner ? projMismatchBanner.querySelector(`[data-edit-account="${{benAcct.id}}"]`) : null;
        checks.projEditRuleBtnPresent = Boolean(editRuleBtn);
        if (editRuleBtn) {{ editRuleBtn.click(); await doc.flush(); }}
        checks.editDialogOpenedFromProjections = doc.getElementById("account-add-dialog").open === true && doc.getElementById("acct-edit-id").value === String(benAcct.id);

        doc.getElementById("acct-add-inherited-rule").value = "ten_year_annual_rmd";
        doc.getElementById("acct-add-inherited-rule").dispatchEvent(new MiniEvent("change"));
        doc.getElementById("acct-add-inherited-initial-divisor").value = "27.4";
        submitFormElement(doc.querySelector(".inline-add-account-form"));
        await doc.flush();

        const acctsAfterPatch = await (await appFetch("/api/accounts")).json();
        const patchedAcct = acctsAfterPatch.find((a) => a.id === benAcct.id);
        checks.benAcctPersisted = Boolean(
          patchedAcct &&
          patchedAcct.is_inherited === true &&
          patchedAcct.inherited_rule === "ten_year_annual_rmd" &&
          Number(patchedAcct.inherited_final_year) === curYr + 8 &&
          Number(patchedAcct.inherited_death_year) === curYr - 2 &&
          Math.abs(Number(patchedAcct.inherited_initial_divisor) - 27.4) < 0.01
        );
        checks.projMismatchBannerClearedAfterFix = !doc.querySelector(
          '[data-accounting-prompt="beneficiary-no-annual-rmd"]'
        );

        const benSel = doc.getElementById("beneficiary-schedule-account-select");
        checks.benAccordionRendered = Boolean(doc.getElementById("beneficiary-rmd-accordion") && benSel);
        if (benSel) {{
          benSel.value = String(benAcct.id);
          benSel.dispatchEvent(new MiniEvent("change"));
          await doc.flush();
        }}
        const benAccAfter = doc.getElementById("beneficiary-rmd-accordion");
        const benText = benAccAfter ? benAccAfter.textContent : "";
        checks.benScheduleRowsRendered =
          Boolean(benAccAfter && benAccAfter.open === true) &&
          benText.includes("Inherited Trad GUI Test") &&
          benText.includes("satisfied YTD") &&
          benText.includes(String(curYr + 8));

        const bucketsCall = win._plotlyCalls.filter((c) => c.hostId === "decum-buckets-chart").slice(-1)[0];
        const cashflowsCall = win._plotlyCalls.filter((c) => c.hostId === "decum-cashflows-chart").slice(-1)[0];
        checks.panel3HasBeneficiaryLine = Boolean(
          bucketsCall && bucketsCall.traces.some((tr) => tr.name === "Beneficiary IRAs")
        );
        const benRmdTrace = cashflowsCall
          ? cashflowsCall.traces.find((tr) => tr.name === "Beneficiary Required RMDs")
          : null;
        const benExtraTrace = cashflowsCall
          ? cashflowsCall.traces.find((tr) => tr.name === "Extra Beneficiary Withdrawals")
          : null;
        checks.panel4HasBeneficiaryBars = Boolean(
          cashflowsCall &&
          benRmdTrace &&
          benExtraTrace &&
          cashflowsCall.traces.some((tr) => tr.name === "Personal Required RMDs") &&
          Number(benRmdTrace.y[0]) > 5000 &&
          Number(benRmdTrace.y[1]) > 5000 &&
          String(benRmdTrace.customdata[0] || "").includes("full year") &&
          String(benRmdTrace.customdata[0] || "").includes("taken YTD")
        );

        const projHtmlText = doc.getElementById("dashboard-grid").textContent;
        checks.zeroForbiddenJargonInBenUi = !/\\b(telemetry|lumpy|statutory|decumulation|waterfall|capex)\\b/i.test(projHtmlText);

        await goTab(doc, "accounts");
        const acctTableText = doc.getElementById("register-accounts-tbody").textContent;
        checks.inheritedBadgeRendered =
          acctTableText.includes(`Inherited · 10-Yr + RMD (${{curYr + 8}})`);

        process.stdout.write(JSON.stringify({{ checks, httpErrors }}));
        """,
    )
    assert res["httpErrors"] == []
    for key, passed in res["checks"].items():
        assert passed is True, f"Check {key!r} failed: got {passed!r}"


def test_welcome_wizard_csv_paste_and_what_if_drawer_wiring(
    live_gui_server: str, tmp_path: Path
):
    """
    Exercises Welcome Wizard, Clipboard CSV/TSV Paste, and Ephemeral What-If Drawer controls end-to-end:
    1. 4-Step Startup Welcome Wizard (`#welcome-wizard-dialog`): Skip setup (`onboarding_completed=true`
       without flipping `profile_configured`), Re-open Setup Guide (`#btn-reopen-welcome-wizard` &
       `[data-reopen-welcome-wizard]`), Step 1 -> Step 2 (`#wizard-step2-form` + partner & retired toggles +
       `#wiz-retirement-contrib`) -> Step 3 (`#wizard-step3-form` + `+ Add account row` + `+ Ticker` +
       remove holding/row) -> Step 4 (`#wizard-quote-fetch-disclosure`, `#btn-wizard-export-backup`,
       `#btn-finish-welcome-wizard`).
    2. Settings `#prof-retirement-contrib` conditional working-only tucking & persistence.
    3. Clipboard CSV/TSV Paste (`#csv-mapper-dialog` `[data-csv-source-mode="paste"]`, `#csv-paste-textarea`,
       `#btn-csv-parse-paste`, and `button[data-open-csv-mapper="paste"]`).
    4. Philosophy callout inside `#program-migration-dialog` (no stale deleted guide button).
    5. Unified 1-to-1 Ephemeral What-If Scenario Drawer (`#btn-toggle-what-if-drawer` + `#what-if-drawer`)
       in both Working and Retired stages (`<= 4` levers, stateless `Run What-If`, `What-If Median` &
       `What-If Plan` Plotly traces, `Reset`, `Save as New Data File…`, and `Apply to Plan`).
    """
    cur_yr = time.gmtime().tm_year
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const {{ doc, win, downloads, httpErrors }} = await bootAppPage();
        const curYr = {cur_yr};
        const checks = {{}};

        // Switch to Demo then create a clean blank datafile so profile_configured=false, onboarding_completed=false
        await appFetch("/api/datafiles/load-demo", {{ method: "POST" }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await doc.flush();
        await goTab(doc, "settings");
        doc.getElementById("btn-datafile-new").click();
        await doc.flush();
        doc.getElementById("datafile-manage-name-input").value = "Phase 1 Onboarding Lab";
        await submitFormElement(doc.getElementById("datafile-manage-form"), doc.getElementById("btn-submit-datafile-manage"));
        await doc.flush();

        // Seed working household & accounts via API (full 4-step Welcome Wizard, TSV paste, and What-If
        // journeys run in real headless Chrome in `tests/e2e/test_e2e_scenario_gui_oracle.py`)
        await appFetch("/api/profile", {{
          method: "PATCH", headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            person_1_name: "Alex", birth_year: curYr - 40, is_retired: false, retirement_age: 60,
            has_partner: true, person_2_name: "Jordan", spouse_birth_year: curYr - 38, spouse_is_retired: false,
            spouse_retirement_age: 60, filing_status: "married_filing_jointly", state: "CO",
            ss_annual_fra: 32000, spouse_ss_annual_fra: 28000, starting_net_pay_annual: 130000,
            starting_trad_contrib_annual: 18000, starting_roth_hsa_contrib_annual: 10000,
            starting_spending_annual: 72000, onboarding_completed: true,
          }}),
        }});
        const checkingAcct = await (await appFetch("/api/accounts", {{
          method: "POST", headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ name: "Family Checking", account_type: "checking", owner: "joint" }}),
        }})).json();
        const wpAcct = await (await appFetch("/api/accounts", {{
          method: "POST", headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ name: "Workplace Savings Plan", account_type: "traditional", owner: "person_1", is_employer_plan: true }}),
        }})).json();
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }}); await doc.flush();

        // 2. Provenance banner on Overview (`starting_estimates`) + `[data-goto-starting-estimates]` -> Settings `#starting-estimates-fieldset`
        await goTab(doc, "overview");
        const provBanner = doc.querySelector('[data-cashflow-provenance="starting_estimates"]');
        const gotoEstBtn = doc.querySelector('[data-goto-starting-estimates="true"]');
        checks.overviewShowsStartingEstimatesProvenance = Boolean(provBanner && gotoEstBtn);
        gotoEstBtn.click();
        await doc.flush();
        const startEstAcc = doc.getElementById("starting-estimates-accordion");
        const startEstFs = doc.getElementById("starting-estimates-fieldset");
        const startTradInp = doc.getElementById("prof-starting-trad-contrib");
        checks.startingEstimatesVisibleWhenBootstrapEligible =
          Boolean(startEstAcc && startEstAcc.open === true && startEstAcc.hidden === false) &&
          startEstFs.hidden === false &&
          Number(startTradInp.value) === 18000;
        startTradInp.value = "20000";
        startTradInp.dispatchEvent(new MiniEvent("input"));
        startTradInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const profAfterRc = await (await appFetch("/api/profile")).json();
        checks.startingTradContribSaved = profAfterRc.starting_trad_contrib_annual === 20000;

        // Exercise `#capex-edit-dialog` `register_linked` guard (disabled on Add, enabled on register-linked Edit)
        await goTab(doc, "projections");
        doc.getElementById("btn-open-add-capex").click();
        await doc.flush();
        const regOptOnAdd = doc.querySelector('#capex-edit-origin option[value="register_linked"]');
        checks.capexRegisterLinkedDisabledOnAdd = Boolean(regOptOnAdd && regOptOnAdd.disabled && regOptOnAdd.hidden);
        doc.querySelector('#capex-edit-dialog [data-close-dialog]').click();
        await doc.flush();

        // 3. Verify file/paste mode toggle buttons on #csv-mapper-dialog (full paste import covered by Chrome Journey 3)
        await goTab(doc, "accounts");
        doc.querySelector('[data-open-dialog="import-dialog"]').click();
        await doc.flush();
        doc.querySelector('#import-dialog [data-open-csv-mapper="paste"]').click();
        await doc.flush();
        const csvDlg = doc.getElementById("csv-mapper-dialog");
        const fileModeBtn = csvDlg.querySelector('[data-csv-source-mode="file"]');
        const pasteModeBtn = csvDlg.querySelector('[data-csv-source-mode="paste"]');
        fileModeBtn.click();
        const switchedToFile = doc.getElementById("csv-source-file-wrap")?.hidden === false;
        pasteModeBtn.click();
        checks.csvOpenedInPasteMode =
          csvDlg.open === true &&
          switchedToFile &&
          doc.getElementById("csv-source-paste-wrap")?.hidden === false &&
          pasteModeBtn.getAttribute("aria-pressed") === "true";
        csvDlg.close();
        await doc.flush();

        // 4. Philosophy callout inside #program-migration-dialog (deleted bill-calendars guide button removed)
        await goTab(doc, "settings");
        doc.getElementById("btn-settings-program-import").click();
        await doc.flush();
        const migDlg = doc.getElementById("program-migration-dialog");
        const migCallout = migDlg.querySelector(".migration-philosophy-callout");
        checks.migCalloutCleanWithoutDeletedGuide =
          migDlg.open === true &&
          Boolean(migCallout && (migCallout.textContent || "").includes("12-month register history")) &&
          migDlg.querySelector('[data-open-guide="why-bill-calendars-and-monthly-budgets-drift"]') === null;
        migDlg.close();
        await doc.flush();

        // 5b. Exercise missing_retirement_contrib_prompt (`[data-open-workplace-contrib]`) when register-only (`bootstrap_threshold_months=0`) + paycheck with $0 401(k) contributions
        await appFetch("/api/transactions", {{
          method: "POST", headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ account_id: checkingAcct.id, posted_date: `${{curYr}}-02-14`, tx_type: "cash_in", payee: "Employer Payroll Deposit", amount: 5500, category: "salary" }}),
        }});
        await appFetch("/api/profile", {{ method: "PATCH", headers: {{ "Content-Type": "application/json" }}, body: JSON.stringify({{ bootstrap_threshold_months: 0 }}) }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }}); await doc.flush();
        await goTab(doc, "overview");
        const wpContribBtn = doc.querySelector("[data-open-workplace-contrib]");
        checks.missingWorkplaceContribPromptShown = Boolean(wpContribBtn);
        wpContribBtn.click(); await doc.flush();
        checks.workplaceContribBtnOpenedTxModal =
          doc.getElementById("transaction-add-dialog")?.open === true &&
          String(doc.getElementById("tx-add-account")?.value) === String(wpAcct.id) &&
          doc.getElementById("tx-add-category")?.value === "contribution";
        doc.querySelector('#transaction-add-dialog [data-close-dialog]').click(); await doc.flush();

        // 6. Retired Projections What-If Scenario Drawer (`Save as New Data File…` + `Apply to Plan` + `#whatif-spouse-plan-end-age`)
        await appFetch("/api/profile", {{
          method: "PATCH", headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ birth_year: curYr - 63, spouse_birth_year: curYr - 62, is_retired: true, spouse_is_retired: true, retirement_age: 60, spouse_retirement_age: 60, bootstrap_threshold_months: 12 }}),
        }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }}); await doc.flush();
        await goTab(doc, "settings");
        const startAccRet = doc.getElementById("starting-estimates-accordion");
        const autoOpenBeforeToggle = Boolean(startAccRet && startAccRet.open === true);
        doc.querySelector("#starting-estimates-accordion summary").click();
        const collapsedAfterToggle = Boolean(startAccRet && startAccRet.open === false);
        doc.querySelector("#starting-estimates-accordion summary").click();
        const reopenedAfterToggle = Boolean(startAccRet && startAccRet.open === true);
        checks.startingWorkingFieldsHiddenWhenAllRetired =
          autoOpenBeforeToggle &&
          collapsedAfterToggle &&
          reopenedAfterToggle &&
          doc.getElementById("starting-estimates-fieldset")?.hidden === false &&
          doc.getElementById("prof-starting-net-pay-wrap")?.hidden === false &&
          doc.getElementById("prof-starting-net-pay")?.disabled === true &&
          doc.getElementById("prof-starting-trad-contrib-wrap")?.hidden === false &&
          doc.getElementById("prof-starting-trad-contrib")?.disabled === true &&
          doc.getElementById("prof-starting-roth-contrib-wrap")?.hidden === false &&
          doc.getElementById("prof-starting-roth-contrib")?.disabled === true &&
          doc.getElementById("prof-starting-spending")?.disabled === false &&
          doc.getElementById("prof-ret-age-wrap")?.hidden === false &&
          doc.getElementById("prof-ret-age")?.disabled === true &&
          doc.getElementById("prof-spouse-ret-age-wrap")?.hidden === false &&
          doc.getElementById("prof-spouse-ret-age")?.disabled === true;

        process.stdout.write(JSON.stringify({{ checks, httpErrors }}));
        """,
    )
    assert res["httpErrors"] == []
    for k, passed in res["checks"].items():
        assert passed is True, f"Check {k!r} failed: got {passed!r}"


def test_portfolios_projections_capex_whatif_wizard_and_sync_oracles(
    tmp_path: Path,
    tmp_db_path: Path,
    live_gui_server: Tuple[str, Path],
):
    """
    GUI & Python oracle verification across Portfolios, Projections, CapEx, Wizard & Sync:
      1. Portfolios (`B-Port-1`, `B-Port-3`, `B-Port-4`): `Signal Buy · <TICKER>` / `Signal Sell · <TICKER>`
         in `Today's Trade Highlights`, `Sortino` column in Multi-Portfolio Comparison, `(Period)` vs
         `(Ann.)` headers in `My Actual Returns`, and `#trade-history-exit-trigger-popover`.
      2. `#capex-edit-dialog` (`B-Mod-1`): conditional `Repeat until year` (`hidden` when `0`), legacy
         `max_cycles` -> implied `end_year` conversion on edit (`max_cycles: null` on save), dynamic
         `#capex-funding-hint` + `"Tax-free IRA QCD ($0 tax)"` badge, and live `Save`-disable validation.
      3. Projections What-If, Scorecard, Stage 2–5 Popovers, Welcome Wizard & Sync (`P1-14`, `B-Proj-1`,
         `B-Proj-2`, `P1-21`, `B-Mod-7`):
           - `#whatif-annual-spend` pre-fills ex-CapEx recurring spend (`annual_spending - amortized_capex_annual`)
             so a `+$1` edit changes `Target FI` by `+1 / swr_dec` rather than `+$275k`.
           - Comparative scorecard plain-English labels + `#scorecard-valuation-popover`.
           - Stage 2/3/4–5 `.eb-popover`s (`#stage2-reserve-bridge-popover`, `#stage3-aca-sepp-popover`,
             `#stage-irmaa-roth-popover`).
           - `#welcome-wizard-dialog` `#wiz-household-size`, post-Step-2 close hydration, and Step 4
             `← Back` non-duplication.
           - Revision-watcher open-`<dialog>` deferral + idle `?prewarm=1` tab cache invalidation.
    """
    from ebenezer.database import (
        create_transaction,
        get_db_connection,
        list_accounts,
        list_capex_items,
        update_user_profile,
    )

    now_yr = eastern_today().year
    swr_pct = 4.0
    swr_dec = swr_pct / 100.0
    expected_one_dollar_fi_delta = 1.0 / swr_dec  # +$25.00, NEVER +$275,000!

    # Ensure >= 2 years of investment share history so `My Actual Returns` has both `< 1yr` (`YTD` -> `Period`)
    # and `>= 1yr` (`Max` -> `Ann.`) windows!
    inv_acct = next(
        a for a in list_accounts(db_path=tmp_db_path)
        if str(a.get("account_type") or "").lower() in ("taxable", "traditional", "roth")
        and not bool(a.get("is_closed")) and str(a.get("portfolio_id") or "primary") == "primary"
    )
    create_transaction(
        account_id=int(inv_acct["id"]), posted_date=f"{now_yr - 2}-01-15", tx_type="shares_in",
        payee="Prior Multi-Year SPY Position", ticker="SPY", shares_delta=10.0, price_per_share=450.0,
        cost_basis_delta=4500.0, category="opening", db_path=tmp_db_path,
    )

    # Seed legacy max_cycles CapEx item directly in SQLite (`max_cycles = 3`, `end_year = NULL`, `recurrence_years = 10`)
    planned_yr = now_yr + 2
    expected_implied_end_yr = planned_yr + (3 - 1) * 10
    with get_db_connection(db_path=tmp_db_path, write=True) as conn:
        cur = conn.execute(
            "INSERT INTO capex_items (name, cost, start_year, target_date, created_date, recurrence_years, "
            "ongoing_annual_spend_delta, origin_type, funding_source, owner, end_year, max_cycles, is_retired, version, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 0.0, 'planned_future', 'standard', 'person_1', NULL, 3, 0, 1, ?)",
            ("Legacy Max Cycles HVAC", -110000.0, planned_yr, f"{planned_yr}-07-01", f"{now_yr}-01-15", 10, f"{now_yr}-01-15T00:00:00Z"),
        )
        legacy_capex_id = int(cur.lastrowid)
    update_user_profile(
        {"is_retired": False, "spouse_is_retired": False, "retirement_spend_mode": "match_current", "swr_target_pct": swr_pct, "mc_runs": 50},
        db_path=tmp_db_path,
    )

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const {{ doc, win, httpErrors }} = await bootAppPage("#portfolios");
        const checks = {{}};

        // --- 1. PORTFOLIOS: Signal Buy / Signal Sell, Sortino, (Period) vs (Ann.), Exit Trigger Popover ---
        const compHeadersText = doc.getElementById("portfolio-comparison-section")?.querySelector("thead")?.textContent || "";
        const compBodyText = doc.getElementById("portfolio-comparison-section")?.querySelector("tbody")?.textContent || "";
        const primSortino = win.WC.state.payload.portfolios_comparison?.[0]?.sortino_ratio;
        checks.multiPortfolioComparisonShowsSortino =
          compHeadersText.includes("Sortino") &&
          primSortino !== null &&
          primSortino !== undefined &&
          compBodyText.includes(Number(primSortino).toFixed(2));

        // Inject synthetic Buy & Sell highlights to verify exact `Signal Buy · <TICKER>` / `Signal Sell · <TICKER>` copy
        const origHighlights = win.WC.state.payload.portfolios_data.primary.trade_highlights;
        win.WC.state.payload.portfolios_data.primary.trade_highlights = [
          {{ ticker: "SPY", action: "BUY", trend_rule: "MMA", prev_signal_pct: 33, latest_signal_pct: 67, delta_exposure_pct: 34, signal_target_dollars: 150000, signal_changed_today: true, as_of_date: "{now_yr}-03-10" }},
          {{ ticker: "QQQ", action: "SELL", trend_rule: "SMA", prev_signal_pct: 100, latest_signal_pct: 0, delta_exposure_pct: -100, signal_target_dollars: 0, signal_changed_today: true, as_of_date: "{now_yr}-03-10" }},
        ];
        win.WC.renderDashboardGrid(); await doc.flush();
        const hlText = doc.getElementById("portfolio-trade-highlights")?.textContent || "";
        checks.tradeHighlightsRenderSignalBuyAndSignalSell = hlText.includes("Signal Buy · SPY") && hlText.includes("Signal Sell · QQQ");
        win.WC.state.payload.portfolios_data.primary.trade_highlights = origHighlights;
        win.WC.renderDashboardGrid(); await doc.flush();

        // Switch to My Actual Returns: verify `(Period)` on YTD vs `(Ann.)` on Max
        doc.querySelector('[data-portfolio-perf-view="actual"]').click(); await doc.flush();
        doc.querySelector('[data-actual-returns-scope="all"]').click(); await doc.flush();
        doc.querySelector('[data-actual-returns-range="ytd"]').click(); await doc.flush();
        const ytdHead = doc.querySelector("#portfolio-performance-section thead")?.textContent || "";
        doc.querySelector('[data-actual-returns-range="max"]').click(); await doc.flush();
        const maxHead = doc.querySelector("#portfolio-performance-section thead")?.textContent || "";
        checks.actualReturnsPeriodVsAnnualizedHeaders = ytdHead.includes("TWR (Period)") && ytdHead.includes("Personal XIRR (Period)") && maxHead.includes("TWR (Ann.)") && maxHead.includes("Personal XIRR (Ann.)");
        doc.querySelector('[data-portfolio-perf-view="backtest"]').click(); await doc.flush();

        // Expand Strategy Trade History accordion & toggle #trade-history-exit-trigger-popover
        const thAcc = doc.getElementById("portfolio-trade-history-accordion");
        thAcc.open = true; thAcc.dispatchEvent(new MiniEvent("toggle")); await doc.flush();
        const exitTrigBtn = doc.getElementById("btn-trade-history-exit-trigger-info"), exitTrigPop = doc.getElementById("trade-history-exit-trigger-popover");
        exitTrigBtn.click(); const exitOpen = Boolean(exitTrigPop && exitTrigPop.hasAttribute("data-popover-open"));
        exitTrigBtn.click(); const exitClosed = Boolean(exitTrigPop && !exitTrigPop.hasAttribute("data-popover-open"));
        checks.exitTriggerPopoverTogglesCleanly = exitOpen && exitClosed && (exitTrigPop?.textContent || "").includes("Trailing Stop");

        // --- 2. PROJECTIONS: What-If P1-14 ex-CapEx Spend, Scorecard, Stage 2/3/4-5 Popovers, CapEx B-Mod-1 ---
        await goTab(doc, "projections"); await doc.flush();
        const scTableText = doc.querySelector("table.scorecard-table")?.textContent || "";
        const scPopBtn = doc.getElementById("btn-scorecard-valuation-info"), scPop = doc.getElementById("scorecard-valuation-popover");
        scPopBtn.click(); const scOpen = Boolean(scPop && scPop.hasAttribute("data-popover-open"));
        scPopBtn.click(); const scClosed = Boolean(scPop && !scPop.hasAttribute("data-popover-open"));
        checks.scorecardLabelsAndValuationPopover =
          scOpen && scClosed && scTableText.includes("Ending Spendable Value (During Your Lifetime)") &&
          scTableText.includes("Ending After-Tax Wealth to Heirs") && scTableText.includes("Lifetime Taxes + Healthcare Cost") &&
          scTableText.includes("Annual Retirement Spending") && scTableText.includes("Annual Income From Investments");

        // What-If #whatif-annual-spend pre-fills permanent_core_annual_spend & +$1 changes Target FI by +1/swr_dec
        const cfTelem = win.WC.state.payload.widgets.cash_flow_run_rate;
        const expectedExCapexSpend = Math.round(Math.max(0, Number(cfTelem.permanent_core_annual_spend)));
        const syntheticBaseline = win.WC.projections.resolveWhatIfBaselineDefaults({{
          user_profile: {{ ...win.WC.state.payload.user_profile, retirement_spend_mode: "match_current", retirement_planning_mode: "fixed_both" }},
          widgets: {{
            ...win.WC.state.payload.widgets,
            cash_flow_run_rate: {{ ...cfTelem, permanent_core_annual_spend: 64000, core_annual_spend: 65200, active_ongoing_spend_delta: 4800, amortized_capex_annual: 11000, true_normalized_annual_run_rate: 81000 }},
          }},
        }});
        doc.getElementById("btn-toggle-what-if-drawer").click(); await doc.flush();
        const wiSpendInp = doc.getElementById("whatif-annual-spend"), prefilledSpend = Number(wiSpendInp.value);
        checks.whatIfPrefillsExCapexRecurringSpend = Number(cfTelem.amortized_capex_annual) >= 11000 && prefilledSpend === expectedExCapexSpend && syntheticBaseline.annual_spending === 64000;
        wiSpendInp.value = String(prefilledSpend + 1); wiSpendInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        doc.getElementById("btn-run-what-if").click(); await doc.flush();
        const wiRes = win.WC.state.whatIfResult;
        const observedFiDelta = Number(wiRes?.what_if?.real?.accumulation?.target_fi_number) - Number(wiRes?.baseline?.real?.accumulation?.target_fi_number);
        doc.getElementById("btn-what-if-reset").click(); await doc.flush();

        // CapEx B-Mod-1: conditional Repeat until year, legacy max_cycles -> implied end_year, QCD hint/badge & Save-disable
        doc.getElementById("btn-open-add-capex").click(); await doc.flush();
        const capexDlg = doc.getElementById("capex-edit-dialog"), capexSubBtn = doc.getElementById("btn-submit-capex-dialog");
        const capexEndWrap = doc.getElementById("capex-edit-end-year-wrap"), capexRecInp = doc.getElementById("capex-edit-recurrence");
        const capexFundSel = doc.getElementById("capex-edit-funding-source"), capexHint = doc.getElementById("capex-funding-hint");
        const hiddenWhenRecZero = capexEndWrap.hidden === true && capexSubBtn.disabled === true;
        doc.getElementById("capex-edit-name").value = "Charitable IRA Gift";
        doc.getElementById("capex-edit-cost").value = "0"; doc.getElementById("capex-edit-cost").dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const disabledWhenZeroCost = capexSubBtn.disabled === true;
        doc.getElementById("capex-edit-cost").value = "-8000";
        doc.getElementById("capex-edit-target-date").value = "{now_yr + 1}-06-01";
        doc.getElementById("capex-edit-created-date").value = "{now_yr + 2}-01-01";
        doc.getElementById("capex-edit-created-date").dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const disabledWhenCreatedAfterTarget = capexSubBtn.disabled === true;
        doc.getElementById("capex-edit-created-date").value = "{now_yr}-02-01";
        doc.getElementById("capex-edit-created-date").dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const enabledWhenStandardValid = capexSubBtn.disabled === false, stdHintText = capexHint.textContent || "";
        capexRecInp.value = "5"; capexRecInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const shownWhenRecPositive = capexEndWrap.hidden === false;
        capexRecInp.value = "0"; capexRecInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        capexFundSel.value = "qcd"; capexFundSel.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        const qcdHintText = capexHint.textContent || "";
        submitFormElement(doc.getElementById("capex-edit-form")); await doc.flush();
        const capexTableText = doc.querySelector('[data-widget-id="capex_register"]')?.textContent || "";
        checks.capexConditionalEndYearQcdBadgeAndSaveDisable =
          hiddenWhenRecZero && disabledWhenZeroCost && disabledWhenCreatedAfterTarget && enabledWhenStandardValid && shownWhenRecPositive &&
          stdHintText.includes("Draws from your linked funding account") && qcdHintText.includes("$111,000/yr") && qcdHintText.includes("70½") && capexTableText.includes("Tax-free IRA QCD ($0 tax)");

        // Edit legacy max_cycles item -> verify implied end_year prefilled & max_cycles: null saved
        let patchCapexBody = null;
        fetchHook = async (urlStr, opts) => {{ if (String(urlStr).includes("/api/capex/{legacy_capex_id}") && opts?.method === "PATCH") patchCapexBody = JSON.parse(opts.body); }};
        win.WC.projections.openEditCapexDialogById({legacy_capex_id}); await doc.flush();
        const prefilledEndYear = doc.getElementById("capex-edit-end-year").value, endWrapVisibleOnLegacy = doc.getElementById("capex-edit-end-year-wrap").hidden === false;
        submitFormElement(doc.getElementById("capex-edit-form")); await doc.flush(); fetchHook = null;
        checks.legacyMaxCyclesConvertedToImpliedEndYearOnEdit = endWrapVisibleOnLegacy && prefilledEndYear === "{expected_implied_end_yr}" && Boolean(patchCapexBody) && patchCapexBody.end_year === {expected_implied_end_yr} && patchCapexBody.max_cycles === null;

        // Stage 2, 3, 4, and 5 .eb-popovers
        const verifyStagePopover = async (stageNum, btnId, popId) => {{
          await appFetch("/api/profile", {{ method: "PATCH", headers: {{ "Content-Type": "application/json" }}, body: JSON.stringify({{ stage_override: stageNum }}) }});
          await win.WC.api.refreshDashboard({{ resetDirtyForms: true }}); await doc.flush();
          const btn = doc.getElementById(btnId), pop = doc.getElementById(popId);
          if (!btn || !pop) return false;
          btn.click(); const opened = pop.hasAttribute("data-popover-open");
          btn.click(); return opened && !pop.hasAttribute("data-popover-open");
        }};
        const s2Ok = await verifyStagePopover(2, "btn-stage2-reserve-bridge-info", "stage2-reserve-bridge-popover");
        const s3Ok = await verifyStagePopover(3, "btn-stage3-aca-sepp-info", "stage3-aca-sepp-popover");
        const s4Ok = await verifyStagePopover(4, "btn-stage-irmaa-roth-info", "stage-irmaa-roth-popover");
        const s5Ok = await verifyStagePopover(5, "btn-stage-irmaa-roth-info", "stage-irmaa-roth-popover");
        const s5RmdOk = await verifyStagePopover(5, "btn-stage5-rmd-table-info", "stage5-rmd-table-popover");
        const profBeforeGap = win.WC.state.payload.user_profile;
        await appFetch("/api/profile", {{
          method: "PATCH", headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ stage_override: 5, has_partner: true, household_size: 2, filing_status: "married_filing_jointly", birth_year: {now_yr - 75}, spouse_birth_year: {now_yr - 60} }}),
        }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }}); await doc.flush();
        const rmdCardGapHtml = doc.querySelector('[data-stage-calculator="stage5-rmd-schedule"]')?.innerHTML || "";
        const rmdPopGapHtml = doc.getElementById("stage5-rmd-table-popover")?.innerHTML || "";
        const s5SpouseGapNoteOk = rmdCardGapHtml.includes("Spouse age difference (15 yrs):") && rmdCardGapHtml.includes("Table II") && rmdPopGapHtml.includes("Spouse age difference (15 yrs):") && rmdPopGapHtml.includes("Table II");
        await appFetch("/api/profile", {{
          method: "PATCH", headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ stage_override: 0, has_partner: Boolean(profBeforeGap.has_partner), household_size: Number(profBeforeGap.household_size || 2), filing_status: profBeforeGap.filing_status || "married_filing_jointly", birth_year: Number(profBeforeGap.birth_year), spouse_birth_year: profBeforeGap.spouse_birth_year ?? null }}),
        }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }}); await doc.flush();
        checks.stage2To5PopoversToggleCleanly = s2Ok && s3Ok && s4Ok && s5Ok && s5RmdOk && s5SpouseGapNoteOk;

        // --- 3. REVISION WATCHER OPEN-<DIALOG> DEFERRAL + IDLE ?prewarm=1 CACHE INVALIDATION ---
        doc.getElementById("btn-open-add-capex").click();
        await doc.flush();
        doc.getElementById("capex-edit-name").value = "In-Progress Draft Item";
        const origGlobalFetch = globalThis.fetch;
        let dashRefreshesWhileDialogOpen = 0;
        let dashRefreshesAfterDialogClose = 0;
        let trackingOpen = true;
        globalThis.fetch = async (input, init) => {{
          const u = typeof input === "string" ? input : String(input?.url || "");
          if (u.endsWith("/api/dashboard")) {{
            if (trackingOpen) dashRefreshesWhileDialogOpen += 1;
            else dashRefreshesAfterDialogClose += 1;
          }}
          return origGlobalFetch(input, init);
        }};
        try {{
          // Out-of-band server mutation bumps state_revision while #capex-edit-dialog is open
          const bumpResp = await origGlobalFetch(BASE_URL + "/api/profile", {{
            method: "PATCH",
            headers: {{ "Content-Type": "application/json" }},
            body: JSON.stringify({{ person_1_name: "Arthur Bump" }}),
          }});
          if (!bumpResp.ok) throw new Error("Expected 200 on out-of-band profile bump, got " + bumpResp.status);
          const revWatcher = win._intervalFns.find((item) => item.ms === 4000);
          await revWatcher.fn();
          await doc.flush();
          const preservedDraftWhileOpen =
            capexDlg.open === true &&
            doc.getElementById("capex-edit-name").value === "In-Progress Draft Item" &&
            dashRefreshesWhileDialogOpen === 0;

          trackingOpen = false;
          capexDlg.close();
          await doc.flush();
          checks.revisionWatcherDefersWhileDialogOpenAndFlushesOnClose =
            preservedDraftWhileOpen && dashRefreshesAfterDialogClose === 1;
        }} finally {{
          globalThis.fetch = origGlobalFetch;
        }}

        // Idle ?prewarm=1 invalidates Portfolios timeframe/backtest cache after Accounts mutation
        await goTab(doc, "portfolios");
        doc.querySelector('[data-portfolio-range="3y"]').click();
        await doc.flush();
        const was3yBefore = win.WC.portfolios.state.ACTIVE_TIMEFRAME === "3y";

        await goTab(doc, "accounts");
        const firstAcctId = win.WC.state.payload.widgets.account_registers.accounts[0].id;
        doc.getElementById("btn-add-register-entry").click();
        await doc.flush();
        doc.getElementById("tx-add-account").value = String(firstAcctId);
        doc.getElementById("tx-add-date").value = "{now_yr}-03-01";
        doc.getElementById("tx-add-type").value = "cash_out";
        doc.getElementById("tx-add-payee").value = "Prewarm Cache Invalidation Test";
        doc.getElementById("tx-add-amount").value = "-25.00";
        submitFormElement(doc.querySelector("#transaction-add-dialog form"));
        await doc.flush();
        const dirtyBeforePrewarm = win.WC.getTab("accounts").needsExitFlush() === true;
        await win.WC.api.runIdleDashboardPrewarmNow();
        await doc.flush();
        checks.idlePrewarmInvalidatesPortfoliosCacheAndClearsExitFlush =
          was3yBefore &&
          dirtyBeforePrewarm &&
          win.WC.getTab("accounts").needsExitFlush() === false &&
          win.WC.portfolios.state.ACTIVE_TIMEFRAME === "max";

        // --- 4. WELCOME WIZARD: #wiz-household-size, Post-Step-2 Close Hydration & Step 4 Back Non-Duplication ---
        const origSlugBeforeWiz = win.WC.state.payload.datafiles.active_slug || "my_household";
        const createDfResp = await appFetch("/api/datafiles", {{ method: "POST", headers: {{ "Content-Type": "application/json" }}, body: JSON.stringify({{ display_name: "Wizard Oracle File", switch_to: true }}) }});
        if (!createDfResp.ok) throw new Error("Failed to create wizard datafile: " + createDfResp.status);
        await appFetch("/api/profile", {{ method: "PATCH", headers: {{ "Content-Type": "application/json" }}, body: JSON.stringify({{ has_partner: false, household_size: 1, filing_status: "single" }}) }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }}); await doc.flush();

        win.WC.ui.openWelcomeWizard(2, {{ resetDraft: true }}); await doc.flush();
        const wizDlg = doc.getElementById("welcome-wizard-dialog"), wizPartnerCb = doc.getElementById("wiz-has-partner"), wizHhInp = doc.getElementById("wiz-household-size");
        wizPartnerCb.checked = false; wizPartnerCb.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        const hh1WhenSingle = wizHhInp.value === "1";
        wizPartnerCb.checked = true; wizPartnerCb.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        const hh2WhenPartner = wizHhInp.value === "2";
        wizHhInp.value = "4"; wizHhInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        doc.getElementById("wiz-p1-name").value = "Maya Wizard"; doc.getElementById("wiz-birth-year").value = "{now_yr - 42}";
        doc.getElementById("wiz-p2-name").value = "Noah Wizard"; doc.getElementById("wiz-spouse-birth-year").value = "{now_yr - 40}";
        submitFormElement(doc.getElementById("wizard-step2-form")); await doc.flush();
        const skipLabelChanged = doc.getElementById("btn-skip-welcome-wizard").textContent === "Finish later";
        wizDlg.querySelector("[data-close-dialog]").click(); await doc.flush();
        checks.wizardHouseholdSizeAndPostStep2CloseHydration = hh1WhenSingle && hh2WhenPartner && skipLabelChanged && win.WC.state.payload.user_profile.person_1_name === "Maya Wizard" && Number(win.WC.state.payload.user_profile.household_size) === 4;
        await appFetch("/api/datafiles/switch", {{ method: "POST", headers: {{ "Content-Type": "application/json" }}, body: JSON.stringify({{ slug: origSlugBeforeWiz }}) }});

        process.stdout.write(JSON.stringify({{ checks, observedFiDelta, httpErrors }}));
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    for k, passed in res["checks"].items():
        assert passed is True, f"Portfolios/Projections oracle check {k!r} failed: got {passed!r}"
    assert res["observedFiDelta"] == pytest.approx(expected_one_dollar_fi_delta, abs=0.5), (
        f"Expected +$1 What-If spend edit to change Target FI by +${expected_one_dollar_fi_delta:.2f}, "
        f"got {res['observedFiDelta']!r}"
    )

    updated_legacy = next(
        it for it in list_capex_items(db_path=tmp_db_path) if int(it["id"]) == legacy_capex_id
    )
    assert int(updated_legacy["end_year"]) == expected_implied_end_yr
    assert updated_legacy["max_cycles"] is None


@pytest.mark.gui
def test_wave2_tax_sepp_card_milestone_lines_and_fi_retirement_gap_callout(
    live_gui_server: str, tmp_path: Path
) -> None:
    """
    Verifies Wave 2 Projections UI enhancements:
      1. Item 6 (`tax_and_sepp_actions` card): hidden in non-Stage-3 when `ytd_tax_action_tracker.visible`
         is False, rendered separately between `lifecycle_telemetry` and `decumulation_tax_projection` when
         `ytd_tax_action_tracker.visible` is True, and always rendered in Stage 3 housing `ytd-tax-action-tracker`
         above `#sepp-accordion` while `stage3-swr-matrix` stays inside `lifecycle_telemetry`.
      2. Item 8: vertical retirement milestone `shapes` + `annotations` on `#decum-buckets-chart` and
         `#decum-cashflows-chart`, `#decum-scope-subtitle`, `#decum-cone-title` retirement range, and
         `#fi-retirement-age-gap-callout` in both `fi-earlier-than-retirement` and `retirement-earlier-than-fi`
         directions + 1-click What-If drawer open.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#projections");
        const checks = {};

        // 1. Default demo_data (Stage 1, working couple retiring 2038 / 2040, no active YTD tracker):
        const origTracker = win.WC.state.payload.widgets.lifecycle_telemetry.ytd_tax_action_tracker;
        win.WC.state.payload.widgets.lifecycle_telemetry.ytd_tax_action_tracker = { visible: false, year: 2026, warnings: [], items: [] };
        win.WC.projections.rerenderProjectionsTab(); await doc.flush();
        checks.stage1NoTrackerHidesActionsCard =
          doc.querySelector('[data-widget-id="tax_and_sepp_actions"]') === null &&
          doc.getElementById("ytd-tax-action-tracker") === null;

        // Check milestone lines on Account Balances & Cashflows charts on demo_data
        const bucketsPlot = doc.getElementById("decum-buckets-chart")?.__plotlyCall;
        const cashflowsPlot = doc.getElementById("decum-cashflows-chart")?.__plotlyCall;
        const expectedConeStartYr = Number((win.WC.state.payload.widgets.decumulation_tax_projection?.retirement_wealth_cone?.years || [])[0]);
        const bShapes = bucketsPlot?.layout?.shapes || [], cShapes = cashflowsPlot?.layout?.shapes || [];
        const bAnnots = bucketsPlot?.layout?.annotations || [], cAnnots = cashflowsPlot?.layout?.annotations || [];
        checks.milestoneLinesAndAnnotationsRendered =
          expectedConeStartYr > Number((win.WC.state.payload.widgets.decumulation_tax_projection?.trajectory || [])[0]?.year || 0) &&
          bShapes.some((s) => s.x0 === expectedConeStartYr && s.line?.dash === "dash") &&
          cShapes.some((s) => s.x0 === expectedConeStartYr && s.line?.dash === "dash") &&
          bAnnots.some((a) => String(a.text || "").includes(`Retirement (${expectedConeStartYr})`)) &&
          cAnnots.some((a) => String(a.text || "").includes(`Retirement (${expectedConeStartYr})`));
        checks.scopeSubtitleAndConeRangeHeading =
          Boolean(doc.getElementById("decum-scope-subtitle")?.textContent.includes(String(expectedConeStartYr))) &&
          Boolean(doc.getElementById("decum-cone-title")?.textContent.includes(`Retirement ${expectedConeStartYr}–`));

        // 2. Stage 1 with visible YTD tracker -> renders dedicated tax_and_sepp_actions card between lifecycle_telemetry and decumulation_tax_projection
        win.WC.state.payload.widgets.lifecycle_telemetry.ytd_tax_action_tracker = {
          visible: true, year: 2026, warnings: [],
          items: [{ id: "roth_p1", action_type: "roth_conversion", title: "Alex Roth Conversion", progress_pct: 40, is_complete: false, drill_filter: "cat:roth_conversion", summary_text: "$20,000 converted of $50,000 target" }],
        };
        win.WC.projections.rerenderProjectionsTab(); await doc.flush();
        const widgetIdsStage1Vis = Array.from(doc.querySelectorAll("#dashboard-grid [data-widget-id]")).map((el) => el.getAttribute("data-widget-id"));
        const lcElVis = doc.querySelector('[data-widget-id="lifecycle_telemetry"]');
        const actElVis = doc.querySelector('[data-widget-id="tax_and_sepp_actions"]');
        checks.stage1VisibleTrackerDedicatedCard =
          widgetIdsStage1Vis.indexOf("lifecycle_telemetry") < widgetIdsStage1Vis.indexOf("tax_and_sepp_actions") &&
          widgetIdsStage1Vis.indexOf("tax_and_sepp_actions") < widgetIdsStage1Vis.indexOf("decumulation_tax_projection") &&
          lcElVis.querySelector("#ytd-tax-action-tracker") === null && actElVis.querySelector("#ytd-tax-action-tracker") !== null;

        // 3. Stage 3 preview -> always renders tax_and_sepp_actions housing ytd-tax-action-tracker + sepp-accordion while stage3-swr-matrix stays in lifecycle_telemetry
        await appFetch("/api/profile", { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ stage_override: 3 }) });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        win.WC.state.payload.widgets.lifecycle_telemetry.ytd_tax_action_tracker = {
          visible: true, year: 2026, warnings: [],
          items: [{ id: "sepp_p1", action_type: "sepp", title: "Alex Rule 72(t) Distribution", progress_pct: 50, is_complete: false, drill_filter: "cat:sepp_distribution", summary_text: "$12,000 taken of $24,000 schedule" }],
        };
        win.WC.projections.rerenderProjectionsTab(); await doc.flush();
        const lcStage3 = doc.querySelector('[data-widget-id="lifecycle_telemetry"]');
        const actStage3 = doc.querySelector('[data-widget-id="tax_and_sepp_actions"]');
        const actHtml3 = actStage3?.innerHTML || "";
        checks.stage3HousesTrackerAndSeppTogether =
          lcStage3.querySelector('[data-stage-calculator="stage3-swr-matrix"]') !== null && lcStage3.querySelector("#sepp-accordion") === null &&
          actStage3 !== null && actStage3.querySelector("#ytd-tax-action-tracker") !== null && actStage3.querySelector("#sepp-accordion") !== null &&
          actHtml3.indexOf('id="ytd-tax-action-tracker"') < actHtml3.indexOf('id="sepp-accordion"');

        await appFetch("/api/profile", { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ stage_override: 0 }) });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true }); await doc.flush();

        // 4. Symmetric >= 2-year Time-to-FI vs Planned retirement age callout (both directions + 1-click What-If)
        const tfiObj = win.WC.state.payload.widgets.lifecycle_telemetry.accumulation_calculators.time_to_fi;
        const origMedFi = tfiObj.median_years_to_fi, origAlreadyFi = tfiObj.already_fi;
        tfiObj.already_fi = false; tfiObj.median_years_to_fi = 3.0; tfiObj.p90_years_to_fi = 5.5;
        win.WC.projections.rerenderProjectionsTab(); await doc.flush();

        const calloutEarlier = doc.getElementById("fi-retirement-age-gap-callout");
        const gapSpendBtn = doc.getElementById("btn-fi-gap-spending-info"), gapSpendPop = doc.getElementById("fi-gap-spending-popover");
        let gapSpendPopToggles = false;
        if (gapSpendBtn && gapSpendPop) {
          gapSpendBtn.click(); const gOpen = gapSpendPop.hasAttribute("data-popover-open");
          gapSpendBtn.click(); gapSpendPopToggles = gOpen && !gapSpendPop.hasAttribute("data-popover-open");
        }
        checks.fiEarlierCalloutRendered =
          calloutEarlier?.getAttribute("data-callout") === "fi-earlier-than-retirement" && (calloutEarlier?.textContent || "").includes("earlier") &&
          gapSpendPopToggles && (gapSpendPop?.textContent || "").includes("How Time-to-FI Annual Spending Is Calculated");

        doc.querySelector('[data-action="whatif-test-retirement-age"]')?.click(); await doc.flush();
        checks.whatIfActionOpenedDrawer =
          doc.getElementById("what-if-drawer") !== null && doc.getElementById("what-if-drawer").hidden === false && doc.getElementById("whatif-ret-age") !== null;

        tfiObj.median_years_to_fi = 30.0;
        tfiObj.p90_years_to_fi = null;
        win.WC.projections.rerenderProjectionsTab();
        await doc.flush();
        const calloutLater = doc.getElementById("fi-retirement-age-gap-callout");
        checks.retEarlierCalloutRendered =
          calloutLater?.getAttribute("data-callout") === "retirement-earlier-than-fi";

        tfiObj.median_years_to_fi = origMedFi;
        tfiObj.already_fi = origAlreadyFi;
        win.WC.state.payload.widgets.lifecycle_telemetry.ytd_tax_action_tracker = origTracker;
        win.WC.projections.rerenderProjectionsTab();
        await doc.flush();

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    for k, ok in res["checks"].items():
        assert ok is True, f"Wave 2 Projections GUI check {k!r} failed: got {ok!r}"


def test_gui_three_mode_retirement_planning_solver_settings_projections_and_whatif(
    live_gui_server: str, tmp_path: Path
):
    """
    Exercises the 3-mode retirement planning solver (`fixed_both` | `solve_age` | `solve_spend`):
      1. Settings `#prof-retirement-planning-mode` + `#btn-retirement-planning-mode-info` popover,
         dynamic field hiding/restoration (`#prof-ret-age-wrap`, `#prof-spouse-ret-age-wrap`,
         `#prof-retirement-spend-mode-wrap`, `#prof-planned-retirement-spend-wrap`), hidden-age
         horizon save tolerance in `solve_age`, and hiding the mode selector when fully retired.
      2. Projections `#fi-planning-mode-annotation` (`data-planning-mode`), suppression of
         `#fi-retirement-age-gap-callout`, `#decum-scope-subtitle` handoff copy, and
         `#accum-wealth-cone-chart` vertical milestone line + annotation across Real vs. Nominal `$`.
      3. What-If drawer `#whatif-planning-mode` dynamic field visibility (`#whatif-ret-age-field-wrap`,
         `#whatif-annual-spend-field-wrap`), `Run What-If`, and `Apply to Plan`.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#settings");
        const checks = {};

        // 1. Default Settings state (`fixed_both` on working household)
        const modeWrap = doc.getElementById("prof-retirement-planning-mode-wrap");
        const modeSel = doc.getElementById("prof-retirement-planning-mode");
        checks.defaultModeFixedBothVisible =
          Boolean(modeWrap && !modeWrap.hidden) &&
          Boolean(modeSel && modeSel.value === "fixed_both") &&
          doc.getElementById("prof-ret-age-wrap")?.hidden === false &&
          doc.getElementById("prof-spouse-ret-age-wrap")?.hidden === false &&
          doc.getElementById("prof-retirement-spend-mode-wrap")?.hidden === false;

        // Info popover opens cleanly
        doc.getElementById("btn-retirement-planning-mode-info").click();
        await doc.flush();
        const modePop = doc.getElementById("retirement-planning-mode-popover");
        checks.modeInfoPopoverOpened =
          Boolean(modePop && modePop.hasAttribute("data-popover-open")) &&
          (modePop.textContent || "").includes("Target spend → solve age") &&
          (modePop.textContent || "").includes("Spending budget ($/yr)") &&
          (modePop.textContent || "").includes("Withdrawal rate → spend");

        // Switch Settings to `solve_age`: hides retirement age inputs, keeps spending controls visible,
        // and saves cleanly even if `plan_end_age` is lowered below the hidden `retirement_age`!
        const retAgeInp = doc.getElementById("prof-ret-age");
        const origRetAgeVal = retAgeInp.value;
        retAgeInp.value = "66";
        retAgeInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        modeSel.value = "solve_age";
        modeSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        checks.solveAgeHidesRetAgeInputsShowsSpend =
          doc.getElementById("prof-ret-age-wrap")?.hidden === false &&
          doc.getElementById("prof-ret-age")?.disabled === true &&
          doc.getElementById("prof-spouse-ret-age-wrap")?.hidden === false &&
          doc.getElementById("prof-spouse-ret-age")?.disabled === true &&
          doc.getElementById("prof-retirement-spend-mode-wrap")?.hidden === false &&
          doc.getElementById("prof-retirement-spend-mode")?.disabled === false;

        const endAgeInp = doc.getElementById("prof-end-age");
        const origEndAgeVal = endAgeInp.value;
        endAgeInp.value = "64";
        endAgeInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        const profAfterHiddenHorizon = await (await appFetch("/api/profile")).json();
        checks.solveAgeSavedWithPlanEndBelowHiddenRetAge =
          profAfterHiddenHorizon.retirement_planning_mode === "solve_age" &&
          profAfterHiddenHorizon.plan_end_age === 64 &&
          doc.getElementById("profile-form-error")?.hidden === true;

        endAgeInp.value = origEndAgeVal;
        endAgeInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        // Navigate to Projections under `solve_age`
        await goTab(doc, "projections");
        const solvedAgePlan = win.WC.state.payload?.solved_retirement_plan;
        const fiAnnotAge = doc.getElementById("fi-planning-mode-annotation");
        const coneCallAge = doc.getElementById("accum-wealth-cone-chart")?.__plotlyCall;
        const ageShapes = coneCallAge?.layout?.shapes || [];
        const ageAnnots = coneCallAge?.layout?.annotations || [];
        checks.projectionsSolveAgeRendered =
          Boolean(solvedAgePlan && solvedAgePlan.active && solvedAgePlan.mode === "solve_age") &&
          doc.getElementById("fi-retirement-age-gap-callout") === null &&
          fiAnnotAge?.getAttribute("data-planning-mode") === "solve_age" &&
          (fiAnnotAge?.textContent || "").includes("Solved Retirement Age") &&
          Boolean(doc.getElementById("decum-scope-subtitle")?.textContent.includes("Retiring at solved FI age")) &&
          (solvedAgePlan.solved_years_to_retirement <= 0 ||
            (ageShapes.some((s) => s.x0 === solvedAgePlan.solved_retirement_year && s.line?.dash === "dash") &&
              ageAnnots.some(
                (a) =>
                  String(a.text || "").includes("Solved Retirement: Age") &&
                  Boolean(a.bgcolor) &&
                  !String(a.bgcolor).endsWith(", 0)")
              )));

        // Jump back to Settings via `Change mode in Settings` button inside `#fi-planning-mode-annotation`
        fiAnnotAge.querySelector('[data-goto-profile-settings="true"]').click();
        await doc.flush();
        checks.annotJumpToSettingsWorked = win.WC.state.activeTab === "settings";

        // Restore `prof-ret-age` before switching to `solve_spend`
        retAgeInp.value = origRetAgeVal;
        modeSel.value = "solve_spend";
        modeSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        checks.solveSpendShowsRetAgeInputsHidesSpend =
          doc.getElementById("prof-ret-age-wrap")?.hidden === false &&
          doc.getElementById("prof-ret-age")?.disabled === false &&
          doc.getElementById("prof-spouse-ret-age-wrap")?.hidden === false &&
          doc.getElementById("prof-spouse-ret-age")?.disabled === false &&
          doc.getElementById("prof-retirement-spend-mode-wrap")?.hidden === false &&
          doc.getElementById("prof-retirement-spend-mode")?.disabled === true &&
          doc.getElementById("prof-planned-retirement-spend-wrap")?.hidden === false &&
          doc.getElementById("prof-planned-retirement-spend")?.disabled === true;

        // Navigate to Projections under `solve_spend` (Real $ then Nominal $)
        await goTab(doc, "projections");
        const solvedSpendPlan = win.WC.state.payload?.solved_retirement_plan;
        const fiAnnotSpendReal = doc.getElementById("fi-planning-mode-annotation");
        const realAnnotTxt = fiAnnotSpendReal?.textContent || "";
        const coneCallSpend = doc.getElementById("accum-wealth-cone-chart")?.__plotlyCall;
        const spendAnnots = coneCallSpend?.layout?.annotations || [];
        checks.projectionsSolveSpendRealRendered =
          Boolean(solvedSpendPlan && solvedSpendPlan.active && solvedSpendPlan.mode === "solve_spend") &&
          doc.getElementById("fi-retirement-age-gap-callout") === null &&
          fiAnnotSpendReal?.getAttribute("data-planning-mode") === "solve_spend" &&
          realAnnotTxt.includes("Achievable Retirement Spending") &&
          realAnnotTxt.includes("Today's Real $") &&
          Boolean(doc.getElementById("decum-scope-subtitle")?.textContent.includes("median spending")) &&
          spendAnnots.some(
            (a) =>
              String(a.text || "").includes("Achievable:") &&
              Boolean(a.bgcolor) &&
              !String(a.bgcolor).endsWith(", 0)")
          );

        // Toggle Nominal $ and verify `#fi-planning-mode-annotation` switches to `Future Nominal $`
        await appFetch("/api/profile", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ projection_dollars_mode: "nominal" }),
        });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();
        const nomAnnotTxt = doc.getElementById("fi-planning-mode-annotation")?.textContent || "";
        checks.projectionsSolveSpendNominalRendered =
          nomAnnotTxt.includes("Future Nominal $") && nomAnnotTxt !== realAnnotTxt;

        await appFetch("/api/profile", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ projection_dollars_mode: "real" }),
        });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();

        // Verify uncommitted `input` on `#prof-swr` in `solve_spend` never pairs new % with pre-edit $ figure
        await goTab(doc, "settings");
        const swrInp = doc.getElementById("prof-swr");
        const origSwrVal = swrInp.value;
        const settledSwrHint = doc.getElementById("prof-swr-hint")?.textContent || "";
        swrInp.value = "3.0";
        swrInp.dispatchEvent(new MiniEvent("input"));
        const liveTypingSwrHint = doc.getElementById("prof-swr-hint")?.textContent || "";
        checks.uncommittedSwrInputAvoidsStaleSolvedDollarPair =
          settledSwrHint.includes("Achievable spending") &&
          liveTypingSwrHint.includes("Applies 3.0% withdrawal rate") &&
          !liveTypingSwrHint.includes("Achievable spending at 3.0%");
        swrInp.value = origSwrVal;
        swrInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        await goTab(doc, "projections");

        // 3. What-If Drawer `#whatif-planning-mode` switching + Run What-If + Apply to Plan
        doc.getElementById("btn-toggle-what-if-drawer").click();
        await doc.flush();
        const wiDrawerEl = doc.getElementById("what-if-drawer");
        const wiModeSel = doc.getElementById("whatif-planning-mode");
        checks.whatIfOpenedInSolveSpend =
          Boolean(wiDrawerEl && wiDrawerEl.querySelectorAll(".form-field").length === 4) &&
          Boolean(wiModeSel && wiModeSel.value === "solve_spend") &&
          doc.getElementById("whatif-annual-spend-field-wrap")?.hidden === false &&
          doc.getElementById("whatif-annual-spend")?.disabled === true &&
          doc.getElementById("whatif-ret-age-field-wrap")?.hidden === false &&
          doc.getElementById("whatif-ret-age")?.disabled === false;

        wiModeSel.value = "solve_age";
        wiModeSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const wiDrawerSolveAge = doc.getElementById("what-if-drawer");
        checks.whatIfSwitchedToSolveAgeVisibility =
          Boolean(wiDrawerSolveAge && wiDrawerSolveAge.querySelectorAll(".form-field").length === 4) &&
          doc.getElementById("whatif-annual-spend-field-wrap")?.hidden === false &&
          doc.getElementById("whatif-annual-spend")?.disabled === false &&
          doc.getElementById("whatif-ret-age-field-wrap")?.hidden === false &&
          doc.getElementById("whatif-ret-age")?.disabled === true;

        doc.getElementById("btn-run-what-if").click();
        await doc.flush();
        checks.whatIfEvaluatedSolveAge =
          doc.getElementById("what-if-delta-strip") !== null &&
          doc.getElementById("btn-what-if-apply")?.disabled === false;

        doc.getElementById("btn-what-if-apply").click();
        await doc.flush();
        const bucketsPlotAfterSolveAge = doc.getElementById("decum-buckets-chart")?.__plotlyCall;
        const solveAgeShapes = bucketsPlotAfterSolveAge?.layout?.shapes || [];
        checks.whatIfAppliedSolveAge =
          win.WC.state.payload?.user_profile?.retirement_planning_mode === "solve_age" &&
          win.WC.state.payload?.solved_retirement_plan?.mode === "solve_age" &&
          !solveAgeShapes.some((s) => s.line?.dash === "dot");

        // Reopen What-If and verify `fixed_both` shows both wraps seeded with solved retirement age
        doc.getElementById("btn-toggle-what-if-drawer").click();
        await doc.flush();
        const wiModeSel2 = doc.getElementById("whatif-planning-mode");
        wiModeSel2.value = "fixed_both";
        wiModeSel2.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.whatIfFixedBothShowsAllFields =
          doc.getElementById("whatif-annual-spend-field-wrap")?.hidden === false &&
          doc.getElementById("whatif-annual-spend")?.disabled === false &&
          doc.getElementById("whatif-ret-age-field-wrap")?.hidden === false &&
          doc.getElementById("whatif-ret-age")?.disabled === false &&
          Number(doc.getElementById("whatif-ret-age")?.value) ===
            Number(win.WC.state.payload?.solved_retirement_plan?.solved_retirement_age);

        // 4. Retired household 2-mode subset (`Spending budget ($/yr)` vs `Withdrawal rate → spend`)
        // across Settings, Projections, and What-If (`retiredFieldCount === 4`), then restore working `fixed_both`
        await goTab(doc, "settings");
        const p1RetSel = doc.getElementById("prof-is-retired");
        const p2RetSel = doc.getElementById("prof-spouse-is-retired");
        p1RetSel.value = "true";
        p2RetSel.value = "true";
        p1RetSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        const optSolveAgeRet = modeSel.querySelector('option[value="solve_age"]');
        const optSolveSpendRet = modeSel.querySelector('option[value="solve_spend"]');
        const optFixedRet = modeSel.querySelector('option[value="fixed_both"]');
        checks.retiredSettingsCoercesSolveAgeToTwoModeFixedBoth =
          doc.getElementById("prof-retirement-planning-mode-wrap")?.hidden === false &&
          modeSel.value === "fixed_both" &&
          Boolean(optSolveAgeRet && !optSolveAgeRet.hidden && optSolveAgeRet.disabled) &&
          optSolveAgeRet?.textContent === "Target spend → solve age" &&
          optSolveSpendRet?.textContent === "Target age → solve spend" &&
          optFixedRet?.textContent === "Enter both age & spend" &&
          doc.getElementById("prof-swr-wrap")?.hidden === false &&
          doc.getElementById("prof-swr")?.disabled === true &&
          (doc.getElementById("prof-swr-hint")?.textContent || "").includes("implied withdrawal rate") &&
          doc.getElementById("prof-retirement-spend-mode-wrap")?.hidden === false &&
          doc.getElementById("prof-retirement-spend-mode")?.disabled === false &&
          (doc.getElementById("prof-retirement-planning-mode-hint")?.textContent || "").includes(
            "spending budget"
          );

        // Switch retired Settings to `solve_spend` + live SWR typing
        modeSel.value = "solve_spend";
        modeSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const swrInpRet = doc.getElementById("prof-swr");
        const origSwrRet = swrInpRet.value;
        swrInpRet.value = "3.5";
        swrInpRet.dispatchEvent(new MiniEvent("input"));
        const retLiveHint = doc.getElementById("prof-retirement-planning-mode-hint")?.textContent || "";
        const retLiveSwrHint = doc.getElementById("prof-swr-hint")?.textContent || "";
        checks.retiredSolveSpendTogglesFieldsAndLiveHints =
          doc.getElementById("prof-swr-wrap")?.hidden === false &&
          doc.getElementById("prof-swr")?.disabled === false &&
          doc.getElementById("prof-retirement-spend-mode-wrap")?.hidden === false &&
          doc.getElementById("prof-retirement-spend-mode")?.disabled === true &&
          doc.getElementById("prof-planned-retirement-spend-wrap")?.hidden === false &&
          doc.getElementById("prof-planned-retirement-spend")?.disabled === true &&
          retLiveHint.includes("3.5% of ") &&
          retLiveHint.includes("current liquid net worth") &&
          retLiveSwrHint === retLiveHint;
        swrInpRet.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        // Navigate to Projections under retired `solve_spend`
        await goTab(doc, "projections");
        const retSolvedPlan = win.WC.state.payload?.solved_retirement_plan;
        const retFiAnnot = doc.getElementById("fi-planning-mode-annotation");
        const retScopeSub = doc.getElementById("decum-scope-subtitle");
        checks.retiredProjectionsSolveSpendRendered =
          Boolean(
            retSolvedPlan &&
              retSolvedPlan.active &&
              retSolvedPlan.effectively_retired === true &&
              retSolvedPlan.mode === "solve_spend"
          ) &&
          retFiAnnot?.getAttribute("data-planning-mode") === "solve_spend" &&
          (retFiAnnot?.textContent || "").includes("Withdrawal-Rate Spending") &&
          Boolean((retScopeSub?.textContent || "").includes("Retired plan on solved"));

        // Open retired What-If drawer in `solve_spend`, verify strictly 4 `.form-field` elements,
        // switch to `fixed_both`, run What-If, and apply
        if (doc.getElementById("what-if-drawer")?.hidden) {
          doc.getElementById("btn-toggle-what-if-drawer").click();
          await doc.flush();
        }
        const retWiDrawer = doc.getElementById("what-if-drawer");
        const retWiModeSel = doc.getElementById("whatif-planning-mode");
        checks.retiredWhatIfSolveSpendHasFourFieldsAndSwr =
          retWiDrawer?.querySelectorAll(".form-field").length === 4 &&
          retWiModeSel?.querySelectorAll("option").length === 2 &&
          retWiModeSel?.value === "solve_spend" &&
          doc.getElementById("whatif-swr") !== null &&
          doc.getElementById("whatif-swr")?.disabled === false &&
          doc.getElementById("whatif-annual-spend") !== null &&
          doc.getElementById("whatif-annual-spend")?.disabled === true;

        retWiModeSel.value = "fixed_both";
        retWiModeSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const retWiDrawerAfter = doc.getElementById("what-if-drawer");
        const retWiSpendInp = doc.getElementById("whatif-annual-spend");
        checks.retiredWhatIfFixedBothHasFourFieldsAndSeededBudget =
          retWiDrawerAfter?.querySelectorAll(".form-field").length === 4 &&
          retWiSpendInp !== null &&
          retWiSpendInp.disabled === false &&
          doc.getElementById("whatif-swr") !== null &&
          doc.getElementById("whatif-swr")?.disabled === true &&
          Number(retWiSpendInp?.value) === Math.round(Number(retSolvedPlan.solved_base_budget || 0));

        doc.getElementById("btn-run-what-if").click();
        await doc.flush();
        const retApplyNote = doc.getElementById("what-if-apply-note")?.textContent || "";
        checks.retiredWhatIfNoteUsesRetiredLabel =
          retApplyNote.includes("Spending budget ($/yr)");

        doc.getElementById("btn-what-if-apply").click();
        await doc.flush();
        checks.retiredWhatIfAppliedFixedBoth =
          win.WC.state.payload?.user_profile?.retirement_planning_mode === "fixed_both" &&
          win.WC.state.payload?.solved_retirement_plan?.active === false;

        // Restore working `fixed_both` state
        await goTab(doc, "settings");
        p1RetSel.value = "false";
        p2RetSel.value = "false";
        swrInpRet.value = origSwrRet;
        modeSel.value = "fixed_both";
        modeSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.restoredFixedBothShowsAllFields =
          doc.getElementById("prof-retirement-planning-mode-wrap")?.hidden === false &&
          doc.getElementById("prof-ret-age-wrap")?.hidden === false &&
          doc.getElementById("prof-ret-age")?.disabled === false &&
          doc.getElementById("prof-swr-wrap")?.hidden === false &&
          doc.getElementById("prof-swr")?.disabled === false &&
          doc.getElementById("prof-retirement-spend-mode-wrap")?.hidden === false &&
          doc.getElementById("prof-retirement-spend-mode")?.disabled === false &&
          modeSel.querySelector('option[value="solve_age"]')?.hidden === false &&
          modeSel.querySelector('option[value="solve_age"]')?.disabled === false;

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    for k, ok in res["checks"].items():
        assert ok is True, f"3-mode solver GUI check {k!r} failed: got {ok!r}"


def test_projections_dp_precision_refinement_sticky_cache_and_cancel(
    live_gui_server: str, tmp_path: Path
):
    """
    Exercises `#btn-proj-dp-precision`, `#btn-proj-dp-precision-info`, `#proj-dp-precision-popover`,
    and `#btn-global-busy-cancel`: cancellable vs non-cancellable busy states, mid-flight cancel
    recovery (`.app-main.inert === false`, `.app-tabs.inert === false`), transition to
    `High Precision Active`, sticky preservation across a minor register expense, and hiding
    the control when Roth conversions are disabled with no expiring Beneficiary IRA.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        const checks = {};

        await goTab(doc, "projections");
        const initBtn = doc.getElementById("btn-proj-dp-precision");
        const infoBtn = doc.getElementById("btn-proj-dp-precision-info");
        const popEl = doc.getElementById("proj-dp-precision-popover");
        const cancelBtn = doc.getElementById("btn-global-busy-cancel");
        const popText = (popEl?.textContent || "").trim();

        checks.initialPrecisionControlsRendered =
          Boolean(initBtn) &&
          initBtn.disabled === false &&
          initBtn.getAttribute("aria-pressed") === "false" &&
          (initBtn.textContent || "").trim() === "High-Precision Pass" &&
          Boolean(infoBtn) &&
          infoBtn.getAttribute("popovertarget") === "proj-dp-precision-popover" &&
          popText.includes("$1,000") &&
          popText.includes("$250") &&
          cancelBtn?.hidden === true;

        // Exercise info popover button
        infoBtn.click();
        await doc.flush();

        // Non-cancellable withGlobalBusy keeps #btn-global-busy-cancel hidden
        let cancelHiddenDuringNormalBusy = false;
        await win.WC.ui.withGlobalBusy("Saving note…", async () => {
          cancelHiddenDuringNormalBusy = doc.getElementById("btn-global-busy-cancel")?.hidden === true;
        });
        checks.cancelHiddenDuringNonCancellableBusy = cancelHiddenDuringNormalBusy;

        // Mid-flight cooperative cancellation via #btn-global-busy-cancel
        let cancelPostCount = 0;
        let sawCancelVisible = false;
        let sawSignalAborted = false;
        fetchHook = async (urlStr, opts) => {
          if (String(urlStr).startsWith("/api/progress/cancel")) {
            cancelPostCount += 1;
            return;
          }
          if (String(urlStr).includes("dp_precision=high")) {
            sawCancelVisible =
              doc.getElementById("global-busy-banner")?.hidden === false &&
              doc.getElementById("btn-global-busy-cancel")?.hidden === false;
            await new Promise((resolve, reject) => {
              if (opts && opts.signal) {
                if (opts.signal.aborted) {
                  sawSignalAborted = true;
                  const err = new Error("The operation was aborted.");
                  err.name = "AbortError";
                  reject(err);
                  return;
                }
                opts.signal.addEventListener("abort", () => {
                  sawSignalAborted = true;
                  const err = new Error("The operation was aborted.");
                  err.name = "AbortError";
                  reject(err);
                });
              }
            });
          }
        };

        const clickPromise = (async () => {
          doc.getElementById("btn-proj-dp-precision").click();
          await new Promise((r) => setTimeout(r, 25));
          doc.getElementById("btn-global-busy-cancel").click();
          await doc.flush();
        })();
        await clickPromise;
        fetchHook = null;

        const mainEl = doc.querySelector(".app-main");
        const tabsEl = doc.querySelector(".app-tabs");
        const noticeAfterCancel = (doc.getElementById("ui-notice-banner")?.textContent || "").trim();
        checks.cancelRestoresInteractiveDomCleanly =
          sawCancelVisible === true &&
          cancelPostCount >= 1 &&
          sawSignalAborted === true &&
          mainEl?.inert === false &&
          tabsEl?.inert === false &&
          doc.getElementById("btn-global-busy-cancel")?.hidden === true &&
          noticeAfterCancel.includes("Cancelled high-precision pass") &&
          (doc.getElementById("btn-proj-dp-precision")?.textContent || "").trim() === "High-Precision Pass";

        // Run real high-precision pass to completion
        doc.getElementById("btn-proj-dp-precision").click();
        await doc.flush();
        const activeBtn = doc.getElementById("btn-proj-dp-precision");
        checks.highPrecisionBecomesActive =
          Boolean(activeBtn) &&
          activeBtn.disabled === true &&
          activeBtn.getAttribute("aria-pressed") === "true" &&
          (activeBtn.textContent || "").trim() === "High Precision Active";

        // Sticky across a minor checking register entry
        const accts = win.WC.state.payload?.widgets?.account_registers?.accounts || [];
        const chk = accts.find((a) => a.account_type === "checking" && !a.is_closed) || accts[0];
        const todayIso = String(win.WC.state.payload?.widgets?.account_registers?.as_of_date || "2026-03-01").slice(0, 10);
        const createdTx = await win.WC.api.request("/api/transactions", {
          method: "POST",
          body: JSON.stringify({ account_id: Number(chk.id), posted_date: todayIso, tx_type: "cash_out", payee: "Coffee Shop", amount: -12.75, category: "dining" }),
        });
        await win.WC.api.refreshDashboard(); await doc.flush();
        const stickyBtn = doc.getElementById("btn-proj-dp-precision");
        checks.stickyHighAcrossMinorRegisterEdit = Boolean(stickyBtn) && stickyBtn.disabled === true && (stickyBtn.textContent || "").trim() === "High Precision Active";

        if (createdTx?.transaction?.id) {
          await win.WC.api.request(`/api/transactions/${createdTx.transaction.id}`, { method: "DELETE" });
        }
        await win.WC.api.refreshDashboard(); await doc.flush();

        // Evaluating a new What-If structural lever runs fast "standard" and re-enables #btn-proj-dp-precision,
        // and clicking #btn-proj-dp-precision refines the active What-If scenario to "high" while preserving draft inputs
        doc.getElementById("btn-toggle-what-if-drawer").click(); await doc.flush();
        const structInp = doc.getElementById("whatif-ret-age") || doc.getElementById("whatif-plan-end-age");
        const isRetAgeInp = structInp?.id === "whatif-ret-age";
        const newStructVal = isRetAgeInp ? String(Math.min(68, Number(structInp.value || 56) + 2)) : String(Math.max(75, Number(structInp.value || 90) - 3));
        structInp.value = newStructVal; structInp.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        doc.getElementById("btn-run-what-if").click(); await doc.flush();

        const btnAfterStdWi = doc.getElementById("btn-proj-dp-precision");
        checks.whatIfStandardReEnablesHighPassBtn =
          win.WC.state.whatIfResult?.what_if?.real?.decumulation?.dp_precision === "standard" &&
          Boolean(btnAfterStdWi) && btnAfterStdWi.disabled === false && (btnAfterStdWi.textContent || "").trim() === "High-Precision Pass";

        btnAfterStdWi.click(); await doc.flush();
        const btnAfterHighWi = doc.getElementById("btn-proj-dp-precision");
        const structInpAfter = doc.getElementById("whatif-ret-age") || doc.getElementById("whatif-plan-end-age");
        checks.whatIfRefinesToHighOnDemand =
          win.WC.state.whatIfResult?.what_if?.real?.decumulation?.dp_precision === "high" &&
          structInpAfter?.value === newStructVal && Boolean(btnAfterHighWi) && btnAfterHighWi.disabled === true && (btnAfterHighWi.textContent || "").trim() === "High Precision Active";

        doc.getElementById("btn-what-if-reset")?.click(); await doc.flush();

        // Hide precision control when do_conversions=false and no expiring Beneficiary IRA exists
        const profNow = await win.WC.api.request("/api/profile");
        const hasInh = accts.some((a) => Boolean(a.is_inherited) && !a.is_closed);
        if (!hasInh) {
          await win.WC.api.request("/api/profile", { method: "PATCH", body: JSON.stringify({ do_conversions: false, expected_version: Number(profNow.version) }) });
          await win.WC.api.refreshDashboard(); await doc.flush();
          checks.hiddenWhenConversionsDisabled = doc.getElementById("btn-proj-dp-precision") === null;
          const profAfter = await win.WC.api.request("/api/profile");
          await win.WC.api.request("/api/profile", { method: "PATCH", body: JSON.stringify({ do_conversions: true, expected_version: Number(profAfter.version) }) });
          await win.WC.api.refreshDashboard(); await doc.flush();
        } else {
          checks.hiddenWhenConversionsDisabled = true;
        }

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    for k, ok in res["checks"].items():
        assert ok is True, f"DP precision GUI check {k!r} failed: got {ok!r}"


def test_overview_boots_with_deferred_projections_and_hydrates_on_tab_visit(
    live_gui_server: str, tmp_path: Path
) -> None:
    """Verifies cold `#overview` boot starts with `projections_deferred === true`, renders identical `#overview` DOM, and hydrates on `goTab(doc, 'projections')`."""
    req = urllib.request.Request(
        f"{live_gui_server}/api/profile",
        data=json.dumps({"mc_runs": 60}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="PATCH",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        assert resp.status == 200

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        """
        const { doc, win, httpErrors } = await bootAppPage("#overview");
        const bootedDeferred = win.WC.state.payload?.projections_deferred === true;
        const ovDomDeferred = doc.getElementById("dashboard-grid")?.innerHTML || "";
        await goTab(doc, "projections");
        const hydratedOnProjections =
          win.WC.state.payload?.projections_deferred === false &&
          Array.isArray(win.WC.state.payload?.widgets?.decumulation_tax_projection?.trajectory) &&
          win.WC.state.payload.widgets.decumulation_tax_projection.trajectory.length > 5 &&
          Boolean(doc.getElementById("decum-cone-chart"));
        await goTab(doc, "overview");
        const ovDomHydrated = doc.getElementById("dashboard-grid")?.innerHTML || "";
        process.stdout.write(JSON.stringify({
          bootedDeferred,
          hydratedOnProjections,
          overviewDomIdentical: ovDomDeferred.length > 200 && ovDomDeferred === ovDomHydrated,
          httpErrors,
        }));
        """,
    )
    assert res["httpErrors"] == []
    assert res["bootedDeferred"] is True
    assert res["hydratedOnProjections"] is True
    assert res["overviewDomIdentical"] is True


def test_projections_reflects_relocation_schedule_a_and_asset_location_without_jargon(
    live_gui_server: str, tmp_path: Path
) -> None:
    """Verifies Projections tab hydrates `schedule_a_deductions`, reflects `future_state` relocation + `local_tax_rate` + `asset_location_mode`, and emits zero banned jargon."""
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        """
        const { doc, win, httpErrors } = await bootAppPage("#projections");
        const checks = {};
        const prof0 = await win.WC.api.request("/api/profile");
        const baseTraj = win.WC.state.payload?.widgets?.decumulation_tax_projection?.trajectory || [];
        const baseTax = baseTraj.reduce((acc, r) => acc + Number(r.state_tax || 0), 0);
        checks.hasScheduleATelemetry =
          typeof win.WC.state.payload?.widgets?.cash_flow_run_rate?.schedule_a_deductions === "object";

        await win.WC.api.request("/api/profile", {
          method: "PATCH",
          body: JSON.stringify({
            state: "NY",
            state_tax_rate: 6.85,
            local_tax_rate: 3.88,
            future_state: "FL",
            future_state_year: 2028,
            itemized_deduction_mode: "custom_override",
            override_property_tax_annual: 15000,
            override_mortgage_interest_annual: 22000,
            override_charitable_annual: 8000,
            extend_salt_cap: true,
            asset_location_mode: "uniform",
            mc_runs: 60,
            expected_version: Number(prof0.version),
          }),
        });
        await win.WC.api.refreshDashboard({ includeProjections: true });
        await doc.flush();

        const nextTraj = win.WC.state.payload?.widgets?.decumulation_tax_projection?.trajectory || [];
        const postMoveRows = nextTraj.filter((r) => Number(r.year) >= 2028);
        checks.postMoveStateTaxZero =
          postMoveRows.length > 0 && postMoveRows.every((r) => Math.abs(Number(r.state_tax || 0)) < 0.01);
        checks.profileReflectedInPayload =
          win.WC.state.payload?.user_profile?.future_state === "FL" &&
          win.WC.state.payload?.user_profile?.asset_location_mode === "uniform" &&
          win.WC.state.payload?.widgets?.cash_flow_run_rate?.schedule_a_deductions?.mode === "custom_override";
        const projText = (doc.getElementById("dashboard-grid")?.textContent || "").toLowerCase();
        checks.noBannedJargonOnProjectionsTab =
          projText.length > 200 &&
          !/(telemetry|lumpy|statutory|decumulation|waterfall|simple moving average)/.test(projText);

        process.stdout.write(JSON.stringify({ checks, baseTax, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    for k, ok in res["checks"].items():
        assert ok is True, f"Step 4 Projections GUI check {k!r} failed: {res['checks']}"


def test_decum_cone_conditional_failure_paths_overlay(live_gui_server: str, tmp_path: Path):
    """Verifies conditional red failure envelope + hairlines on `#decum-cone-chart` across plan/scale toggles."""
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        await goTab(doc, "projections");
        const checks = {};
        const payload = win.WC.projections.getEffectiveProjectionsPayload(win.WC.state.payload);
        const dec = JSON.parse(JSON.stringify(payload.widgets.decumulation_tax_projection));
        const yrs = dec.retirement_wealth_cone.years;
        const emptyFail = { failure_count: 0, total_runs: 60, failure_min: [], failure_max: [], failure_paths: [] };
        Object.assign(dec.retirement_wealth_cone, emptyFail);
        if (dec.naive_retirement_wealth_cone) Object.assign(dec.naive_retirement_wealth_cone, emptyFail);
        win.WC.projections.mountDecumulationMosaicCharts(dec, payload);
        checks.zeroFailuresNoRedTraces = doc.getElementById("decum-cone-chart").__plotlyCall.names.every((n) => !String(n).includes("Depleted"));

        const pA = yrs.map((_, i) => (i < 5 ? 900000 - i * 190000 : 0));
        const pB = yrs.map((_, i) => (i < 8 ? 950000 - i * 125000 : 0));
        dec.retirement_wealth_cone.p10 = yrs.map((_, i) => 600000 + i * 5000);
        Object.assign(dec.retirement_wealth_cone, { failure_count: 2, total_runs: 60, failure_min: yrs.map((_, i) => Math.min(pA[i], pB[i])), failure_max: yrs.map((_, i) => Math.max(pA[i], pB[i])), failure_paths: [pA, pB] });
        Object.assign(win.WC.projections.state, { PROJECTIONS_CHART_SCALE: "log", CONE_TAX_MODE: "optimal" });
        win.WC.projections.mountDecumulationMosaicCharts(dec, payload);
        const cLog = doc.getElementById("decum-cone-chart").__plotlyCall;
        const hairLog = cLog.traces.find((t) => t.name === "Depleted Paths (2/60)");
        checks.logFailureBandAndFloor = cLog.traces[0].name === "Depleted path upper" && cLog.traces[1].fillcolor === "rgba(217, 48, 37, 0.14)" && Boolean(hairLog) && hairLog.hoverinfo === "skip" && hairLog.y.includes(null) && cLog.names.some((n) => String(n).includes("Survival Floor") || String(n).includes("Depletion Floor"));
        win.WC.projections.state.CONE_TAX_MODE = "naive";
        win.WC.projections.mountDecumulationMosaicCharts(dec, payload);
        const cNaive = doc.getElementById("decum-cone-chart").__plotlyCall;
        checks.naiveZeroFailuresLockedAxis = cNaive.names.every((n) => !String(n).includes("Depleted")) && JSON.stringify(cNaive.layout.yaxis.range) === JSON.stringify(cLog.layout.yaxis.range);
        Object.assign(win.WC.projections.state, { CONE_TAX_MODE: "optimal", PROJECTIONS_CHART_SCALE: "linear" });
        win.WC.projections.mountDecumulationMosaicCharts(dec, payload);
        const hairLin = doc.getElementById("decum-cone-chart").__plotlyCall.traces.find((t) => t.name === "Depleted Paths (2/60)");
        checks.linearStopsAtZeroWithNullGap = Boolean(hairLin) && hairLin.y.includes(0) && hairLin.y.includes(null);
        Object.assign(dec.retirement_wealth_cone, { failure_count: 1, total_runs: 60, failure_min: pA, failure_max: pA, failure_paths: [pA] });
        win.WC.projections.mountDecumulationMosaicCharts(dec, payload);
        const cSingle = doc.getElementById("decum-cone-chart").__plotlyCall;
        checks.singleFailureOmitsBandPreservesFullX0 = cSingle.traces[0].name === "Depleted Paths (1/60)" && cSingle.traces[0].x.length === yrs.length;
        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    assert all(res["checks"].values()), f"Projections cone failure overlay check failed: {res['checks']}"


@pytest.mark.fast_non_projection_mc
def test_projections_ss_claiming_age_sweep_streaming_drift_whatif_and_static_demo(
    live_gui_server: str, tmp_path: Path
) -> None:
    """
    Exercises Social Security Claiming Age Sweep (`proj_ss_sweep.js`) end-to-end:
      1. Placement after `table.scorecard-table` + `<span>`-only `<summary>`, 1-click shortcuts
         from Stage 4 header & retired What-If `#whatif-ss-age-field-wrap` (preserving 4 `.form-field`s),
         and `#ss-claiming-sweep-popover`.
      2. Non-blocking SSE streaming (`busyDepth === 0`, `.app-main.inert === false`, revision deferral),
         live `<progress>`, mid-stream cell click + `updated_cells_crossover`, dynamic `viz_config`
         green/red `WC.rgba` tints, Stop -> partial save -> Resume (`resume_partial: true`) -> Complete.
      3. 2-pill `Partial draft` vs `Last complete` switcher, 3-state `"Data as of YYYY-MM-DD"` drift
         banner (`current`, `minor_drift`, `assumptions_changed` + `change_items`), `Past` / `Locked`
         badges, 1-person `Single` disable-in-place `#ss-sweep-anchor-p2`, `Load into What-If`
         (`POST /api/projections/what-if`), `Clear Saved` (`DELETE`), and `static_demo` read-only mode.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#projections");
        const checks = {};
        const mkSlice = (obj, tax = 510000, hlth = 180000, conv = 440000, solv = true, depAge = null) => ({
          objective_value: obj, lifetime_spend_optimal: 2400000, ending_objective_value: obj - 2400000,
          terminal_wealth_optimal: obj - 2400000, retiree_spendable_optimal: obj - 2150000,
          optimal_ending_gross_wealth: obj + 500000, ending_roth_bal: 1900000, lifetime_tax_optimal: tax,
          lifetime_health_optimal: hlth, lifetime_irmaa_surcharges: 32000, lifetime_aca_subsidies: 48000,
          total_conversions: conv, lifetime_rmd_optimal: 260000, solvency_passed: solv, depleted_age: depAge,
        });
        const mkCell = (key, c1, c2, realObj, nomObj, crossAge) => ({
          key, c1, c2, crossover_age_vs_anchor: crossAge, real: mkSlice(realObj), nominal: mkSlice(nomObj),
        });
        const ages = [62, 63, 64, 65, 66, 67, 68, 69, 70];
        const statusElig = Object.fromEntries(ages.map((a) => [String(a), "eligible"]));
        const fullDomain = {
          has_partner: true, c1_ages: ages, c2_ages: ages, c1_eligible_ages: ages, c2_eligible_ages: ages,
          c1_status_by_age: statusElig, c2_status_by_age: statusElig, eligible_count: 81,
          default_anchor_c1: 67, default_anchor_c2: 67, can_run_sweep: true, disabled_reason: null,
        };

        // 1. Placement, <span>-only <summary>, and popover
        const decCardHtml = doc.querySelector('[data-widget-id="decumulation_tax_projection"]')?.innerHTML || "";
        const acc = doc.getElementById("ss-claiming-sweep-accordion");
        checks.placedAfterScorecardWithSpanOnlySummary =
          Boolean(acc) && decCardHtml.includes("Cumulative Retirement Spending") &&
          decCardHtml.indexOf("scorecard-table") < decCardHtml.indexOf('id="ss-claiming-sweep-accordion"') &&
          acc.querySelector("summary h2, summary h3, summary h4") === null;
        doc.getElementById("btn-ss-claiming-sweep-info").click();
        const pop = doc.getElementById("ss-claiming-sweep-popover");
        checks.popoverExplainsFullEngineAndCrossover =
          Boolean(pop?.hasAttribute("data-popover-open")) &&
          (pop?.textContent || "").includes("IRMAA") &&
          (pop?.textContent || "").includes("50% spousal") &&
          (pop?.textContent || "").includes("Crossover Age");
        doc.getElementById("btn-ss-claiming-sweep-info").click();

        // 2. Shortcuts from Stage 4 header and Retired What-If drawer (strictly 4 .form-field groups)
        await appFetch("/api/profile", { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ stage_override: 4, is_retired: true, spouse_is_retired: true }) });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true }); await doc.flush();
        doc.querySelector('[data-stage-calculator="stage4-ss-claiming"] [data-action="open-ss-claiming-sweep"]').click();
        await doc.flush();
        const stage4OpenedSweep = doc.getElementById("ss-claiming-sweep-accordion")?.open === true;
        doc.getElementById("ss-claiming-sweep-accordion").querySelector("summary").click(); await doc.flush();
        doc.getElementById("btn-toggle-what-if-drawer").click(); await doc.flush();
        const wiDrawer = doc.getElementById("what-if-drawer");
        const wiFourFieldsPreserved = wiDrawer?.querySelectorAll(".form-field").length === 4;
        doc.querySelector('#whatif-ss-age-field-wrap [data-action="open-ss-claiming-sweep"]').click(); await doc.flush();
        checks.shortcutsFromStage4AndWhatIfOpenSweep = stage4OpenedSweep && wiFourFieldsPreserved && doc.getElementById("ss-claiming-sweep-accordion")?.open === true;
        await appFetch("/api/profile", { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ stage_override: 0, is_retired: false, spouse_is_retired: false }) });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true }); await doc.flush();

        // 2b. Live unmocked SSE round-trip against real FastAPI `/api/projections/ss-sweep/stream` + `DELETE` (Single age 69 -> 2 cells: 69, 70)
        const profOrig = await (await appFetch("/api/profile")).json();
        const curYr = Number(win.WC.fmt.todayIsoLocal().slice(0, 4));
        await appFetch("/api/profile", { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ filing_status: "single", has_partner: false, household_size: 1, birth_year: curYr - 69, is_retired: true, ss_claim_age: 70, ss_annual_fra: 34000 }) });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true }); await doc.flush();
        doc.getElementById("btn-run-ss-sweep").click(); await doc.flush();
        const liveSaved = win.WC.state.payload.widgets.decumulation_tax_projection.saved_ss_sweep?.complete;
        const liveBanner = doc.getElementById("ss-sweep-provenance-banner")?.textContent || "";
        doc.getElementById("btn-clear-ss-sweep").click(); await doc.flush();
        const liveCleared = win.WC.state.payload.widgets.decumulation_tax_projection.saved_ss_sweep?.complete === null;
        checks.realFastApiSseRoundTripAndDelete = Boolean(liveSaved && liveSaved.completed_count === 2 && liveSaved.cells?.["69"] && liveSaved.cells?.["70"] && liveBanner.includes("Plan inputs unchanged") && liveCleared);
        await appFetch("/api/profile", { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ filing_status: profOrig.filing_status, has_partner: profOrig.has_partner, household_size: profOrig.household_size, birth_year: profOrig.birth_year, is_retired: profOrig.is_retired, ss_claim_age: profOrig.ss_claim_age, ss_annual_fra: profOrig.ss_annual_fra }) });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true }); await doc.flush();

        // 3. Non-blocking chunked SSE stream -> mid-stream inspection + diverging tints -> Stop -> Resume -> Done
        win.WC.state.payload.widgets.decumulation_tax_projection.saved_ss_sweep = {
          optimization_goal: "heirs", objective_label: "Ending After-Tax Wealth to Heirs",
          domain: fullDomain, complete: null, partial: null,
        };
        win.WC.projections.rerenderProjectionsTab(); await doc.flush();
        doc.getElementById("ss-sweep-anchor-p1").value = "66";
        doc.getElementById("ss-sweep-anchor-p1").dispatchEvent(new MiniEvent("change"));
        doc.getElementById("ss-sweep-corner-scouts").checked = false;
        doc.getElementById("ss-sweep-corner-scouts").dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        const origFetch = globalThis.fetch;
        const enc = new TextEncoder();
        let streamReqs = [], cancelCount = 0, deleteUrls = [], releaseFirstStream = null;
        const c6667 = mkCell("66:67", 66, 67, 4000000, 7200000, null);
        const c7062 = mkCell("70:62", 70, 62, 4250000, 7650000, null);
        const c6262 = mkCell("62:62", 62, 62, 3820000, 6900000, null);
        const partialObj = {
          optimization_goal: "heirs", objective_label: "Ending After-Tax Wealth to Heirs", status: "partial",
          anchor_c1: 66, anchor_c2: 67, anchor_key: "66:67", best_key_real: "70:62", best_key_nominal: "70:62",
          has_partner: true, include_corner_scouts: false, dp_precision: "standard", eligible_count: 81, completed_count: 3,
          as_of_local_date: "2026-12-28", cells: { "66:67": c6667, "70:62": { ...c7062, crossover_age_vs_anchor: 79 }, "62:62": c6262 },
          staleness_diff: { as_of_local_date: "2026-12-28", today_local_date: "2026-12-28", days_elapsed: 0, freshness_state: "current", can_resume_partial: true, max_balance_drift_pct: 0, change_items: [] },
        };
        const completeObj = {
          ...partialObj, status: "complete", completed_count: 81,
          staleness_diff: { ...partialObj.staleness_diff, freshness_state: "current" },
        };

        globalThis.fetch = async (input, init) => {
          const u = typeof input === "string" ? input : String(input?.url || "");
          if (u.endsWith("/api/projections/ss-sweep/stream")) {
            const body = JSON.parse(init.body);
            streamReqs.push(body);
            if (!body.resume) {
              const stream = new ReadableStream({
                async start(controller) {
                  controller.enqueue(enc.encode(`event: meta\ndata: ${JSON.stringify({ optimization_goal: "heirs", objective_label: "Ending After-Tax Wealth to Heirs", domain: fullDomain, anchor_c1: 66, anchor_c2: 67, anchor_key: "66:67", eligible_count: 81, completed_count: 0, resumed_cells: {}, in_flight_keys: ["66:67", "70:62", "62:62", "70:70"], as_of_local_date: "2026-12-28" })}\n\n`));
                  controller.enqueue(enc.encode(`event: cell\ndata: ${JSON.stringify({ cell: c7062, completed_count: 1, eligible_count: 81, in_flight_keys: ["66:67", "62:62", "70:70"], best_key_real: "70:62", best_key_nominal: "70:62", elapsed_sec: 2 })}\n\n`));
                  controller.enqueue(enc.encode(`event: cell\ndata: ${JSON.stringify({ cell: c6667, completed_count: 2, eligible_count: 81, in_flight_keys: ["62:62", "70:70"], best_key_real: "70:62", best_key_nominal: "70:62", elapsed_sec: 4, updated_cells_crossover: { "70:62": 79 } })}\n\n`));
                  controller.enqueue(enc.encode(`event: cell\ndata: ${JSON.stringify({ cell: c6262, completed_count: 3, eligible_count: 81, in_flight_keys: ["70:70"], best_key_real: "70:62", best_key_nominal: "70:62", elapsed_sec: 5 })}\n\n`));
                  await new Promise((r) => { releaseFirstStream = r; });
                  controller.enqueue(enc.encode(`event: cancelled\ndata: ${JSON.stringify({ partial: partialObj, complete: null, completed_count: 3, eligible_count: 81, state_revision: 99, elapsed_sec: 6 })}\n\n`));
                  controller.close();
                },
              });
              return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
            }
            const resText =
              `event: meta\ndata: ${JSON.stringify({ optimization_goal: "heirs", objective_label: "Ending After-Tax Wealth to Heirs", domain: fullDomain, anchor_c1: 66, anchor_c2: 67, anchor_key: "66:67", eligible_count: 81, completed_count: 3, resumed_cells: partialObj.cells, in_flight_keys: [], as_of_local_date: "2026-12-28" })}\n\n` +
              `event: done\ndata: ${JSON.stringify({ sweep: completeObj, state_revision: 100, elapsed_sec: 8 })}\n\n`;
            return new Response(resText, { status: 200, headers: { "Content-Type": "text/event-stream" } });
          }
          if (u.endsWith("/api/projections/ss-sweep/cancel")) {
            cancelCount += 1;
            if (releaseFirstStream) releaseFirstStream();
            return new Response(JSON.stringify({ cancelled: true }), { status: 200, headers: { "Content-Type": "application/json" } });
          }
          if (u.includes("/api/projections/ss-sweep?") && init?.method === "DELETE") {
            deleteUrls.push(u);
            return new Response(JSON.stringify({ deleted: true, state_revision: 101 }), { status: 200, headers: { "Content-Type": "application/json" } });
          }
          return origFetch(input, init);
        };

        try {
          doc.getElementById("btn-run-ss-sweep").click();
          await new Promise((r) => setTimeout(r, 40));

          const midStatus = doc.getElementById("ss-sweep-progress-status")?.textContent || "";
          const runtimeNoteCouple = doc.getElementById("ss-sweep-runtime-note")?.textContent || "";
          const midProg = doc.getElementById("ss-sweep-progress-bar");
          const bestCellMid = doc.querySelector('[data-ss-sweep-cell="70:62"]');
          const worstCellMid = doc.querySelector('[data-ss-sweep-cell="62:62"]');
          const solvingCellMid = doc.querySelector('[data-ss-sweep-cell="70:70"]');
          checks.midStreamNonBlockingAndDivergingVizTints =
            win.WC.state.busyDepth === 0 &&
            doc.getElementById("btn-run-ss-sweep")?.getAttribute("aria-describedby") === "ss-sweep-runtime-note" &&
            runtimeNoteCouple.includes("typically 1–3 minutes") && runtimeNoteCouple.includes("Resume Remaining Pairs") &&
            doc.querySelector(".app-main")?.inert === false &&
            win.WC.getTab("projections").shouldDeferBackgroundRefresh() === true &&
            midStatus.includes("Testing pair 3 of 81 (1 in progress)") &&
            midProg?.getAttribute("value") === "3" && midProg?.getAttribute("max") === "81" &&
            (bestCellMid?.textContent || "").includes("+$250,000") &&
            (bestCellMid?.textContent || "").includes("Highest so far") &&
            String(bestCellMid?.getAttribute("style") || "").includes("rgba(24, 128, 56,") &&
            String(worstCellMid?.getAttribute("style") || "").includes("rgba(217, 48, 37,") &&
            (solvingCellMid?.textContent || "").includes("Solving…");

          // Click finished cell mid-stream + check updated_cells_crossover ("Age 79")
          bestCellMid.click();
          const midInspect = doc.getElementById("ss-sweep-inspection-strip")?.textContent || "";
          checks.midStreamCellClickAndRetroactiveCrossover =
            midInspect.includes("Age 79") && midInspect.includes("+$250,000") && midInspect.includes("Modeled Total (Spent + Ending)") && midInspect.includes("$2,400,000") && midInspect.includes("$1,850,000");

          // Stop Sweep -> saves partial -> enables Resume Remaining 78 Pairs
          doc.getElementById("btn-stop-ss-sweep").click();
          await doc.flush();
          const resumeBtn = doc.getElementById("btn-resume-ss-sweep");
          checks.stoppedSweepEnablesResumePartial =
            cancelCount === 1 &&
            Boolean(resumeBtn && !resumeBtn.hidden && !resumeBtn.disabled) &&
            (resumeBtn?.textContent || "").includes("Resume Remaining 78 Pairs");

          // Resume -> completes -> clears partial, updates revision, shows "Data as of 2026-12-28 · Plan inputs unchanged"
          resumeBtn.click();
          await doc.flush();
          const bannerCurrent = doc.getElementById("ss-sweep-provenance-banner");
          checks.resumedAndCompletedWithCurrentProvenance =
            streamReqs.length === 2 &&
            streamReqs[0].anchor_ss_claim_age === 66 && streamReqs[0].include_corner_scouts === false && streamReqs[0].resume === false &&
            streamReqs[1].resume === true &&
            bannerCurrent?.getAttribute("data-freshness-state") === "current" &&
            (bannerCurrent?.textContent || "").includes("Data as of 2026-12-28 · Plan inputs unchanged");

          // Metric toggle (`Total Outcome ($)`) + anchor cell ("Starting ages")
          doc.querySelector('[data-ss-sweep-metric="total"]').click(); await doc.flush();
          doc.querySelector('[data-ss-sweep-cell="66:67"]').click(); await doc.flush();
          const anchorInspect = doc.getElementById("ss-sweep-inspection-strip")?.textContent || "";
          checks.metricToggleTotalAndAnchorCrossover =
            (doc.querySelector('[data-ss-sweep-cell="70:62"]')?.textContent || "").includes("$4,250,000") &&
            anchorInspect.includes("Starting ages");
          doc.querySelector('[data-ss-sweep-metric="delta"]').click(); await doc.flush();

          // Load 70:62 into What-If -> hits live POST /api/projections/what-if!
          doc.querySelector('[data-ss-sweep-cell="70:62"]').click(); await doc.flush();
          doc.getElementById("btn-ss-sweep-load-whatif").click(); await doc.flush();
          checks.loadIntoWhatIfEvaluatedLiveScenario =
            doc.getElementById("what-if-drawer")?.hidden === false &&
            win.WC.projections.state.WHAT_IF_DIRTY_KEYS.has("ss_claim_age") &&
            win.WC.projections.state.WHAT_IF_DRAFT?.ss_claim_age === 70 &&
            win.WC.projections.state.WHAT_IF_DRAFT?.spouse_ss_claim_age === 62 &&
            Boolean(win.WC.state.whatIfResult?.what_if);

          // 3-state drift banner (`minor_drift` & `assumptions_changed` + change_items) + 2-pill complete/partial slot switcher
          const svRef = win.WC.state.payload.widgets.decumulation_tax_projection.saved_ss_sweep;
          svRef.complete.staleness_diff = { as_of_local_date: "2026-12-20", freshness_state: "minor_drift", change_items: ["Liquid balance +1.4%"] };
          svRef.partial = { ...partialObj, staleness_diff: { as_of_local_date: "2026-12-28", freshness_state: "assumptions_changed", can_resume_partial: false, change_items: ["Planned retirement spending changed ($72,000 → $85,000)"] } };
          win.WC.projections.state.SS_SWEEP_VIEW_SLOT = "auto";
          win.WC.projections.refreshSsSweepDomInPlace();
          const slotSw = doc.getElementById("ss-sweep-slot-switcher");
          const amberTxt = doc.getElementById("ss-sweep-provenance-banner")?.textContent || "";
          const resumeHiddenWhenCannotResume = doc.getElementById("btn-resume-ss-sweep")?.hidden === true;
          doc.querySelector('[data-ss-sweep-slot="complete"]').click(); await doc.flush();
          const minorTxt = doc.getElementById("ss-sweep-provenance-banner")?.textContent || "";
          checks.twoSlotSwitcherAndThreeStateDriftBanners =
            slotSw?.hidden === false &&
            amberTxt.includes("Data as of 2026-12-28 · Plan assumptions changed") &&
            amberTxt.includes("Planned retirement spending changed") &&
            resumeHiddenWhenCannotResume &&
            minorTxt.includes("Data as of 2026-12-20 · Minor balance drift") &&
            minorTxt.includes("Liquid balance +1.4%");

          // 1-person Single household (`has_partner: false`) + Past/Locked badges + Clear Saved DELETE
          svRef.domain = {
            has_partner: false, c1_ages: ages, c2_ages: [], c1_eligible_ages: [65, 66, 67, 68, 69, 70], c2_eligible_ages: [],
            c1_status_by_age: { "62": "ineligible_past", "63": "ineligible_past", "64": "locked_past_claim", "65": "eligible", "66": "eligible", "67": "eligible", "68": "eligible", "69": "eligible", "70": "eligible" },
            c2_status_by_age: {}, eligible_count: 6, default_anchor_c1: 67, default_anchor_c2: null, can_run_sweep: true, disabled_reason: null,
          };
          svRef.partial = null;
          svRef.complete = {
            ...completeObj, has_partner: false, anchor_c1: 67, anchor_c2: null, anchor_key: "67", best_key_real: "70", best_key_nominal: "70",
            eligible_count: 6, completed_count: 6,
            cells: { "67": mkCell("67", 67, null, 2100000, 3800000, null), "70": mkCell("70", 70, null, 2290000, 4150000, null) },
          };
          win.WC.projections.refreshSsSweepDomInPlace();
          const p2Sel = doc.getElementById("ss-sweep-anchor-p2");
          const lockedTags = Array.from(doc.querySelectorAll(".ss-sweep-cell-locked")).map((el) => el.textContent.trim());
          const noCrossInspect = doc.getElementById("ss-sweep-inspection-strip")?.textContent || "";
          doc.getElementById("btn-clear-ss-sweep").click();
          await doc.flush();
          checks.singleHouseholdPastLockedAndClearSaved =
            Boolean(p2Sel?.disabled) &&
            (doc.getElementById("ss-sweep-runtime-note")?.textContent || "").includes("typically under 30 seconds") &&
            doc.getElementById("ss-sweep-anchor-p2-wrap")?.classList.contains("is-mode-inactive") === true &&
            lockedTags.includes("Past") && lockedTags.includes("Locked") &&
            noCrossInspect.includes("Not reached by plan end") &&
            deleteUrls.length === 1 && deleteUrls[0].includes("optimization_goal=heirs") &&
            doc.getElementById("ss-sweep-provenance-banner")?.hidden === true;

          // 4. Static demo read-only mode: sweep actions disabled, heatmap inspection & Nominal $ toggle interactive
          win.WC.state.runtimeConfig.mode = "static_demo";
          win.WC.state.payload.widgets.decumulation_tax_projection.saved_ss_sweep = {
            optimization_goal: "heirs", objective_label: "Ending After-Tax Wealth to Heirs",
            domain: fullDomain, complete: completeObj, partial: null,
          };
          win.WC.projections.rerenderProjectionsTab(); await doc.flush();
          const staticButtonsDisabled =
            doc.getElementById("btn-run-ss-sweep")?.disabled === true &&
            doc.getElementById("btn-clear-ss-sweep")?.disabled === true &&
            doc.getElementById("btn-ss-sweep-load-whatif")?.disabled === true &&
            (doc.getElementById("ss-sweep-action-hint")?.textContent || "").includes("Static browser demo");
          doc.querySelector('[data-ss-sweep-metric="total"]').click(); await doc.flush();
          doc.querySelector('[data-ss-sweep-cell="62:62"]').click(); await doc.flush();
          const realInspect6262 = (doc.getElementById("ss-sweep-inspection-strip")?.textContent || "").includes("$3,820,000");
          win.WC.state.payload.user_profile.projection_dollars_mode = "nominal";
          win.WC.projections.refreshSsSweepDomInPlace();
          const nomInspect6262 = (doc.getElementById("ss-sweep-inspection-strip")?.textContent || "").includes("$6,900,000");
          checks.staticDemoInteractiveInspectionReadOnlyActions = staticButtonsDisabled && realInspect6262 && nomInspect6262;
        } finally {
          globalThis.fetch = origFetch;
          win.WC.state.runtimeConfig.mode = "local";
          win.WC.state.payload.user_profile.projection_dollars_mode = "real";
        }

        const gridTxt = (doc.getElementById("dashboard-grid")?.textContent || "").toLowerCase();
        checks.zeroBannedJargonInSweepDom = !/\b(telemetry|lumpy|statutory|decumulation|waterfall|capex|regime|arbitrage|real-time|research-grade|deep-dive)\b/.test(gridTxt);
        checks.zeroTitleAttributes = doc.querySelectorAll("#ss-claiming-sweep-accordion [title]").length === 0;

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    for k, ok in res["checks"].items():
        assert ok is True, f"SS claiming sweep GUI check {k!r} failed: got {ok!r}"



