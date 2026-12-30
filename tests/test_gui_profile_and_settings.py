"""
GUI Tests for Two-Person Inline Profile Form Mutations, Settings Categories,
Polling, Datafiles, Backups, Bounds Parity, and Optimistic Concurrency (409).
"""
from ebenezer.finance.date_utils import eastern_today

from datetime import timedelta
import json
from pathlib import Path
import time
from typing import Any, Dict

import pytest

from tests._gui_dom_harness import (
    _run_node_gui_scenario,
    live_gui_server,
)
from ebenezer.finance.tax_engine import get_irmaa_tier_cost

__all__ = ["live_gui_server"]

pytestmark = [pytest.mark.gui, pytest.mark.fast_non_projection_mc]


def _run_profile_form_mutation_shard(
    tmp_path: Path,
    live_gui_server: str,
    field_cases_js: str,
    *,
    include_header_checks: bool = False,
) -> Dict[str, Any]:
    """Runs a parallelizable slice of `#profile-form` input mutations against `live_gui_server`."""
    header_js = (
        r"""
        const dom1 = await allTabsDom();
        const dom2 = await allTabsDom();

        // Jump from Projections -> Settings via `[data-goto-profile-settings="true"]`
        await goTab(doc, "projections");
        doc.querySelector('[data-goto-profile-settings="true"]').click();
        await doc.flush();
        const jumpedToSettings = doc.getElementById("settings-extras").hidden === false;
        const appBarPlainDataStatus = doc.getElementById("btn-app-freshness")?.textContent === "Data status";
        const noManualSaveButtons =
          doc.getElementById("btn-save-profile") === null &&
          doc.getElementById("btn-reset-profile-form") === null &&
          doc.getElementById("profile-sticky-save-bar") === null;
        const initiallyClean = doc.getElementById("profile-save-status")?.textContent === "Saved automatically";

        // Verify `input` updates live hints and shows 'Editing…' WITHOUT mid-keystroke PATCH or dashboard fetch
        let inputPatchCount = 0;
        let settingsDashFetchCount = 0;
        fetchHook = async (urlStr, opts) => {
          if (String(urlStr).includes("/api/profile") && opts && (opts.method === "PATCH" || opts.method === "PUT")) {
            inputPatchCount += 1;
          }
          if (String(urlStr).includes("/api/dashboard") && !String(urlStr).includes("prewarm=1")) {
            settingsDashFetchCount += 1;
          }
        };
        const byInp = doc.getElementById("prof-birth-year");
        byInp.value = "1850";
        byInp.dispatchEvent(new MiniEvent("input"));
        const invalidBirthYearHint = doc.getElementById("prof-p1-age-hint").textContent;
        byInp.value = "1964";
        byInp.dispatchEvent(new MiniEvent("input"));
        const validYearHint = doc.getElementById("prof-p1-age-hint").textContent;
        byInp.value = String(nowYear - 64);
        byInp.dispatchEvent(new MiniEvent("input"));
        await doc.flush();
        const editingBadgeShown = doc.getElementById("profile-save-status")?.textContent === "Editing…";
        const zeroMidKeystrokePatches = inputPatchCount === 0 && settingsDashFetchCount === 0;
        const ageHint64 = doc.getElementById("prof-p1-age-hint").textContent;

        // Implicit Enter submission (`submitFormElement(form, null)`) saves `birth_year`, computes age 52 with zero YYYY-01-01 synthesis, & defers dashboard fetch!
        const target52By = String(nowYear - 52);
        doc.getElementById("prof-birth-year").value = target52By;
        doc.getElementById("prof-birth-year").dispatchEvent(new MiniEvent("input"));
        submitFormElement(doc.getElementById("profile-form"), null);
        await doc.flush();
        win.WC.api.cancelIdleDashboardPrewarm?.();
        const savedBadgeAfterEnter =
          doc.getElementById("profile-save-status")?.textContent ===
          "Saved · Projections update when you leave Settings";
        const zeroDashFetchWhileOnSettings = settingsDashFetchCount === 0 && inputPatchCount === 1;
        const profAfterEnter = await (await appFetch("/api/profile")).json();

        // Verify blank required field blocks auto-save, sets aria-invalid="true", shows #profile-form-error, & preserves DB
        const p1NameInp = doc.getElementById("prof-p1-name");
        const origP1Name = p1NameInp.value;
        p1NameInp.value = "";
        p1NameInp.dispatchEvent(new MiniEvent("input"));
        p1NameInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const profAfterInvalid = await (await appFetch("/api/profile")).json();
        const invalidBlockedAndFlagged =
          p1NameInp.getAttribute("aria-invalid") === "true" &&
          doc.getElementById("profile-form-error")?.hidden === false &&
          profAfterInvalid.person_1_name === origP1Name;

        // Fix field and verify focusout auto-saves silently, then leaving Settings triggers single deferred GET /api/dashboard
        p1NameInp.value = "Auto Saved Name";
        p1NameInp.dispatchEvent(new MiniEvent("input"));
        doc.getElementById("profile-form").dispatchEvent(new MiniEvent("focusout"));
        await doc.flush();
        win.WC.api.cancelIdleDashboardPrewarm?.();
        const profAfterFocusout = await (await appFetch("/api/profile")).json();
        const dashCountBeforeTabExit = settingsDashFetchCount;
        await goTab(doc, "projections");
        const dashCountAfterTabExit = settingsDashFetchCount;
        fetchHook = null;
        const focusoutSavedAndDeferredRecalcOnce =
          profAfterFocusout.person_1_name === "Auto Saved Name" &&
          p1NameInp.getAttribute("aria-invalid") === "false" &&
          dashCountBeforeTabExit === 0 &&
          dashCountAfterTabExit === 1;

        Object.assign(headerChecks, {
          deterministic: dom1 === dom2,
          jumpedToSettings,
          appBarPlainDataStatus,
          noManualSaveButtons,
          initiallyClean,
          editingBadgeShown,
          zeroMidKeystrokePatches,
          invalidBirthYearHint,
          validYearHint,
          ageHint64,
          savedBadgeAfterEnter,
          zeroDashFetchWhileOnSettings,
          enterSavedBirthYear: profAfterEnter.birth_year,
          enterSavedBirthDateRemoved: profAfterEnter.birth_date === undefined,
          enterSavedAge: profAfterEnter.age,
          invalidBlockedAndFlagged,
          focusoutSavedAndDeferredRecalcOnce,
        });
        """
        if include_header_checks
        else ""
    )

    script = (
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        const grid = doc.getElementById("dashboard-grid");
        const TABS = ["overview", "accounts", "portfolios", "projections", "settings"];
        const nowYear = Number(win.WC.fmt.todayIsoLocal().slice(0, 4));
        const origByVal = Number(doc.getElementById("prof-birth-year").value);
        const headerChecks = {};

        async function allTabsDom() {
          const visitOrder =
            win.WC.state.activeTab === "settings"
              ? ["projections", "overview", "accounts", "portfolios", "settings"]
              : TABS;
          const byTab = {};
          for (const tab of visitOrder) {
            await goTab(doc, tab);
            byTab[tab] = normalizeGridHtml(
              tab === "settings"
                ? doc.getElementById("settings-extras")?.innerHTML || ""
                : grid.innerHTML
            );
          }
          await goTab(doc, "overview");
          return TABS.map((tab) => byTab[tab]).join("|");
        }
        async function allTabsText() {
          const visitOrder =
            win.WC.state.activeTab === "settings"
              ? ["projections", "overview", "accounts", "portfolios", "settings"]
              : TABS;
          const byTab = {};
          for (const tab of visitOrder) {
            await goTab(doc, tab);
            byTab[tab] =
              tab === "settings"
                ? doc.getElementById("settings-extras")?.textContent || ""
                : grid.textContent;
          }
          await goTab(doc, "overview");
          return TABS.map((tab) => byTab[tab]).join("|");
        }
        """
        + header_js
        + r"""
        const baseProfile = await (await appFetch("/api/profile")).json();
        baseProfile.birth_year = origByVal;

        async function resetProfileToBase({ runFullPoll = false } = {}) {
          await appFetch("/api/profile", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              person_1_name: baseProfile.person_1_name,
              birth_year: origByVal,
              retirement_age: baseProfile.retirement_age,
              is_retired: Boolean(baseProfile.is_retired),
              ss_annual_fra: baseProfile.ss_annual_fra,
              ss_claim_age: baseProfile.ss_claim_age,
              pension_annual: baseProfile.pension_annual,
              pension_start_age: baseProfile.pension_start_age,
              pension_end_age: baseProfile.pension_end_age,
              pension_has_cola: Boolean(baseProfile.pension_has_cola),
              has_partner: Boolean(baseProfile.has_partner),
              person_2_name: baseProfile.person_2_name,
              spouse_birth_year: baseProfile.spouse_birth_year,
              spouse_retirement_age: baseProfile.spouse_retirement_age,
              spouse_plan_end_age: baseProfile.spouse_plan_end_age ?? 95,
              spouse_is_retired: Boolean(baseProfile.spouse_is_retired),
              joint_paycheck_p1_share_pct: baseProfile.joint_paycheck_p1_share_pct ?? 50,
              spouse_ss_annual_fra: baseProfile.spouse_ss_annual_fra,
              spouse_ss_claim_age: baseProfile.spouse_ss_claim_age,
              spouse_pension_annual: baseProfile.spouse_pension_annual,
              spouse_pension_start_age: baseProfile.spouse_pension_start_age,
              spouse_pension_end_age: baseProfile.spouse_pension_end_age,
              spouse_pension_has_cola: Boolean(baseProfile.spouse_pension_has_cola),
              filing_status: baseProfile.filing_status,
              household_size: baseProfile.household_size,
              plan_end_age: baseProfile.plan_end_age,
              state: baseProfile.state,
              state_tax_rate: baseProfile.state_tax_rate,
              retirement_spend_mode: baseProfile.retirement_spend_mode ?? "match_current",
              planned_retirement_spend: baseProfile.planned_retirement_spend ?? 0,
              bootstrap_threshold_months: baseProfile.bootstrap_threshold_months ?? 12,
              starting_net_pay_annual: baseProfile.starting_net_pay_annual ?? 0,
              starting_trad_contrib_annual: baseProfile.starting_trad_contrib_annual ?? 0,
              starting_roth_hsa_contrib_annual: baseProfile.starting_roth_hsa_contrib_annual ?? 0,
              starting_spending_annual: baseProfile.starting_spending_annual ?? 0,
              swr_target_pct: baseProfile.swr_target_pct,
              aca_benchmark_premium: baseProfile.aca_benchmark_premium,
              prior_2yr_magi: baseProfile.prior_2yr_magi,
              prior_1yr_magi: baseProfile.prior_1yr_magi,
              legacy_tax_rate: baseProfile.legacy_tax_rate ?? 0.24,
              inflation_rate: baseProfile.inflation_rate ?? 0.025,
              projection_dollars_mode: baseProfile.projection_dollars_mode ?? "real",
              retirement_return_basis: baseProfile.retirement_return_basis ?? "auto",
              spending_policy: baseProfile.spending_policy,
              swr_adjustment: baseProfile.swr_adjustment ?? 50,
              change_cap_upper: baseProfile.change_cap_upper ?? 5.0,
              change_cap_lower: baseProfile.change_cap_lower ?? 2.5,
              withdrawal_floor: baseProfile.withdrawal_floor ?? 90,
              mc_runs: baseProfile.mc_runs ?? 250,
              slippage_rate_pct: baseProfile.slippage_rate_pct ?? 0.05,
              do_conversions: baseProfile.do_conversions !== false,
              extend_senior_bonus: Boolean(baseProfile.extend_senior_bonus),
              trend_strategy_overrides: baseProfile.trend_strategy_overrides || {},
              tracked_market_tickers: baseProfile.tracked_market_tickers ?? "DIA, SPY, QQQ, ^IRX, ^TNX",
              intraday_poll_interval: baseProfile.intraday_poll_interval ?? "1h",
              stage_override: 0,
              enable_sepp: Boolean(baseProfile.enable_sepp),
            }),
          });
          if (runFullPoll) {
            doc.getElementById("btn-refresh-now").click();
            await doc.flush();
          } else {
            await win.WC.api.refreshDashboard({ resetDirtyForms: true, includeProjections: true });
            await doc.flush();
          }
          const latestProf = await (await appFetch("/api/profile")).json();
          baseProfile.age = latestProf.age;
          return latestProf;
        }

        const fieldCases = [
        """
        + field_cases_js
        + r"""
        ];

        const mutatedMap = {};
        const baselineCache = new Map();
        let irmaaText = "";
        let didInitialFullPoll = false;
        for (const fc of fieldCases) {
          const baseProfNow = await resetProfileToBase({ runFullPoll: !didInitialFullPoll });
          didInitialFullPoll = true;
          if (fc.stageOverride) {
            await goTab(doc, "settings");
            const stageEl = doc.getElementById("prof-stage-override");
            stageEl.value = fc.stageOverride;
            stageEl.dispatchEvent(new MiniEvent("change"));
            await doc.flush();
          }
          if (fc.spendingPolicy) {
            await goTab(doc, "settings");
            const policyEl = doc.getElementById("prof-spending-policy");
            policyEl.value = fc.spendingPolicy;
            policyEl.dispatchEvent(new MiniEvent("change"));
            await doc.flush();
          }
          if (fc.retirementSpendMode) {
            await goTab(doc, "settings");
            const retModeEl = doc.getElementById("prof-retirement-spend-mode");
            retModeEl.value = fc.retirementSpendMode;
            retModeEl.dispatchEvent(new MiniEvent("change"));
            await doc.flush();
          }
          const presetKey = JSON.stringify({
            stage: fc.stageOverride || "",
            policy: fc.spendingPolicy || "",
            mode: fc.retirementSpendMode || "",
          });
          let cleanEntry = baselineCache.get(presetKey);
          if (!cleanEntry) {
            const domSnap = await allTabsDom();
            const profSnap =
              fc.stageOverride || fc.spendingPolicy || fc.retirementSpendMode
                ? await (await appFetch("/api/profile")).json()
                : baseProfNow;
            cleanEntry = { cleanDom: domSnap, cleanProf: profSnap };
            baselineCache.set(presetKey, cleanEntry);
          }
          const { cleanDom, cleanProf } = cleanEntry;
          await goTab(doc, "settings");
          if (fc.revealStartingEstimates && !doc.getElementById("starting-estimates-accordion")?.open) {
            doc.querySelector("#starting-estimates-accordion summary").click();
          }
          const el = doc.getElementById(fc.id);
          if (fc.checked !== undefined) {
            el.checked = fc.checked;
          } else {
            el.value = fc.value;
          }
          el.dispatchEvent(new MiniEvent("input"));
          el.dispatchEvent(new MiniEvent(fc.commitEvent || "change"));
          await doc.flush();

          const afterDom = await allTabsDom();
          const afterProf = await (await appFetch("/api/profile")).json();
          mutatedMap[fc.id] = afterDom !== cleanDom || JSON.stringify(afterProf) !== JSON.stringify(cleanProf);
          if (fc.id === "prof-magi-2yr") {
            irmaaText = await allTabsText();
          }
        }

        process.stdout.write(JSON.stringify({
          headerChecks,
          mutatedMap,
          irmaaText,
          httpErrors
        }));
        """
    )
    return _run_node_gui_scenario(tmp_path, live_gui_server, script)


def test_inline_profile_form_mutations_shard_1_person_1(
    live_gui_server: str, tmp_path: Path
):
    """
    Shard 1/4 of `#profile-form` (`Profile & Tax Details`):
    Baseline render determinism, `[data-goto-profile-settings="true"]` jump, dirty badge,
    `#btn-reset-profile-form`, implicit Enter save, and 10 Person 1 fields.
    """
    res = _run_profile_form_mutation_shard(
        tmp_path,
        live_gui_server,
        r"""
          { id: "prof-p1-name", value: "Jordan" },
          { id: "prof-birth-year", value: String(nowYear - 51) },
          { id: "prof-ret-age", value: "59" },
          { id: "prof-is-retired", value: "true" },
          { id: "prof-end-age", value: "90" },
          { id: "prof-ss-fra", value: "52000" },
          { id: "prof-ss-age", value: "70" },
          { id: "prof-pension", value: "24000" },
          { id: "prof-pension-start", value: "60" },
          { id: "prof-pension-cola", checked: true },
          { id: "prof-pension-end", value: "85" },
        """,
        include_header_checks=True,
    )
    assert res["httpErrors"] == []
    hc = res["headerChecks"]
    assert hc["deterministic"] is True
    assert hc["jumpedToSettings"] is True
    assert hc["appBarPlainDataStatus"] is True
    assert hc["noManualSaveButtons"] is True
    assert hc["initiallyClean"] is True
    assert hc["editingBadgeShown"] is True
    assert hc["zeroMidKeystrokePatches"] is True
    assert hc["invalidBirthYearHint"] == "Enter 4-digit birth year"
    assert "Age " in hc["validYearHint"]
    assert "Age 64" in hc["ageHint64"]
    assert hc["savedBadgeAfterEnter"] is True
    assert hc["zeroDashFetchWhileOnSettings"] is True
    assert hc["enterSavedBirthDateRemoved"] is True
    assert hc["enterSavedAge"] == 52
    assert isinstance(hc["enterSavedBirthYear"], int)
    assert hc["invalidBlockedAndFlagged"] is True
    assert hc["focusoutSavedAndDeferredRecalcOnce"] is True

    failed = [fid for fid, ok in res["mutatedMap"].items() if not ok]
    assert failed == [], f"Profile Shard 1 fields failed to persist/mutate: {failed}"
    assert len(res["mutatedMap"]) == 11


def test_inline_profile_form_mutations_shard_2_person_2(
    live_gui_server: str, tmp_path: Path
):
    """Shard 2/4 of `#profile-form`: partner toggle, spouse end age, joint paycheck share, and Person 2 fields."""
    res = _run_profile_form_mutation_shard(
        tmp_path,
        live_gui_server,
        r"""
          { id: "prof-has-partner", checked: false },
          { id: "prof-p2-name", value: "Taylor" },
          { id: "prof-spouse-birth-year", value: String(nowYear - 43) },
          { id: "prof-spouse-ret-age", value: "58" },
          { id: "prof-spouse-end-age", value: "91" },
          { id: "prof-spouse-is-retired", value: "true" },
          { id: "prof-joint-pay-share", value: "65" },
          { id: "prof-spouse-ss-fra", value: "38000" },
          { id: "prof-spouse-ss-age", value: "62" },
          { id: "prof-spouse-pension", value: "18000" },
        """,
    )
    assert res["httpErrors"] == []
    failed = [fid for fid, ok in res["mutatedMap"].items() if not ok]
    assert failed == [], f"Profile Shard 2 fields failed to persist/mutate: {failed}"
    assert len(res["mutatedMap"]) == 10


def test_inline_profile_form_mutations_shard_3_tax_and_spending(
    live_gui_server: str, tmp_path: Path
):
    """Shard 3/4 of `#profile-form`: spouse pension/COLA bounds, filing status, household size, state tax, retirement spend mode/budget, and starting estimates."""
    res = _run_profile_form_mutation_shard(
        tmp_path,
        live_gui_server,
        r"""
          { id: "prof-spouse-pension-start", value: "60" },
          { id: "prof-spouse-pension-cola", checked: true },
          { id: "prof-spouse-pension-end", value: "82" },
          { id: "prof-filing-status", value: "single" },
          { id: "prof-household-size", value: "3" },
          { id: "prof-state", value: "AK" },
          { id: "prof-state-tax", value: "8.8" },
          { id: "prof-retirement-spend-mode", value: "planned_budget" },
          { id: "prof-planned-retirement-spend", value: "124000", retirementSpendMode: "planned_budget" },
          { id: "prof-bootstrap-threshold", value: "6", revealStartingEstimates: true },
          { id: "prof-starting-net-pay", value: "145000", revealStartingEstimates: true },
          { id: "prof-starting-trad-contrib", value: "23500", revealStartingEstimates: true },
          { id: "prof-starting-roth-contrib", value: "14000", revealStartingEstimates: true },
          { id: "prof-starting-spending", value: "68000", revealStartingEstimates: true },
        """,
    )
    assert res["httpErrors"] == []
    failed = [fid for fid, ok in res["mutatedMap"].items() if not ok]
    assert failed == [], f"Profile Shard 3 fields failed to persist/mutate: {failed}"
    assert len(res["mutatedMap"]) == 14


def test_inline_profile_form_mutations_shard_4_healthcare_and_stage(
    live_gui_server: str, tmp_path: Path
):
    """Shard 4/5 of `#profile-form`: SWR, ACA/IRMAA healthcare cliffs, estate tax, optimization goal, inflation, and dollars mode."""
    res = _run_profile_form_mutation_shard(
        tmp_path,
        live_gui_server,
        r"""
          { id: "prof-swr", value: "3.5" },
          { id: "prof-aca-premium", value: "24000" },
          { id: "prof-magi-2yr", value: "320000", stageOverride: "4" },
          { id: "prof-magi-1yr", value: "290000" },
          { id: "prof-legacy-tax", value: "32" },
          { id: "prof-optimization-goal", value: "self" },
          { id: "prof-inflation-rate", value: "3.2" },
          { id: "prof-dollars-mode", value: "nominal" },
        """,
    )
    assert res["httpErrors"] == []
    failed = [fid for fid, ok in res["mutatedMap"].items() if not ok]
    assert failed == [], f"Profile Shard 4 fields failed to persist/mutate: {failed}"
    assert len(res["mutatedMap"]) == 8

    expected_irmaa_cost, expected_irmaa_tier = get_irmaa_tier_cost(
        320000.0, "married_filing_jointly", 2
    )
    assert expected_irmaa_cost > 0
    assert f"Tier {expected_irmaa_tier}" in res["irmaaText"]
    assert "headroom" in res["irmaaText"]


def test_inline_profile_form_mutations_shard_5_guardrails_polling_and_swr_hints(
    live_gui_server: str, tmp_path: Path
):
    """Shard 5/5 of `#profile-form`: guardrails, tracked market tickers, stage override, SEPP, and live `#prof-swr-hint`."""
    res = _run_profile_form_mutation_shard(
        tmp_path,
        live_gui_server,
        r"""
          { id: "prof-spending-policy", value: "dynamic" },
          { id: "prof-swr-adjustment", value: "120", spendingPolicy: "dynamic" },
          { id: "prof-change-cap-upper", value: "12.5", spendingPolicy: "dynamic" },
          { id: "prof-change-cap-lower", value: "6", spendingPolicy: "dynamic" },
          { id: "prof-withdrawal-floor", value: "75", spendingPolicy: "dynamic", commitEvent: "focusout" },
          { id: "prof-tracked-market-tickers", value: "SPY, QQQ, ^TNX" },
          { id: "prof-intraday-poll-interval", value: "15m" },
          { id: "prof-stage-override", value: "4" },
          { id: "prof-enable-sepp", checked: true, stageOverride: "3" },
        """,
    )
    assert res["httpErrors"] == []
    failed = [fid for fid, ok in res["mutatedMap"].items() if not ok]
    assert failed == [], f"Profile Shard 5 fields failed to persist/mutate: {failed}"
    assert len(res["mutatedMap"]) == 9

    swr_hint_res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        await goTab(doc, "settings");
        const hintEl = doc.getElementById("prof-swr-hint");
        const spendModeHintEl = doc.getElementById("prof-retirement-spend-mode-hint");
        const swrEl = doc.getElementById("prof-swr");
        const spendModeEl = doc.getElementById("prof-retirement-spend-mode");
        const manualEl = doc.getElementById("prof-planned-retirement-spend");
        const dollarsInfoBtn = doc.getElementById("btn-dollars-mode-info");
        const dollarsPopover = doc.getElementById("dollars-mode-popover");

        const initialHint = hintEl ? hintEl.textContent : "";
        const initialSpendModeHint = spendModeHintEl ? spendModeHintEl.textContent : "";

        spendModeEl.value = "planned_budget";
        spendModeEl.dispatchEvent(new MiniEvent("change"));
        manualEl.value = "100000";
        manualEl.dispatchEvent(new MiniEvent("input"));
        const plannedSpendModeHint = spendModeHintEl ? spendModeHintEl.textContent : "";
        swrEl.value = "3";
        swrEl.dispatchEvent(new MiniEvent("input"));
        const hint3pct = hintEl ? hintEl.textContent : "";

        swrEl.value = "2";
        swrEl.dispatchEvent(new MiniEvent("input"));
        const hint2pct = hintEl ? hintEl.textContent : "";

        swrEl.value = "0";
        swrEl.dispatchEvent(new MiniEvent("input"));
        const hintZeroSwr = hintEl ? hintEl.textContent : "";

        process.stdout.write(JSON.stringify({
          httpErrors,
          ariaDescribedBy: swrEl.getAttribute("aria-describedby"),
          hasDollarsPopover: Boolean(dollarsInfoBtn && dollarsPopover && dollarsInfoBtn.getAttribute("popovertarget") === "dollars-mode-popover"),
          initialHint,
          initialSpendModeHint,
          plannedSpendModeHint,
          hint3pct,
          hint2pct,
          hintZeroSwr,
        }));
        """,
    )
    assert swr_hint_res["httpErrors"] == []
    assert swr_hint_res["ariaDescribedBy"] == "prof-swr-hint"
    assert swr_hint_res["hasDollarsPopover"] is True
    assert "Target FI nest egg:" in swr_hint_res["initialHint"]
    assert "12m register" in swr_hint_res["initialHint"] and "Big Purchases" in swr_hint_res["initialHint"]
    assert "$56,400/yr" in swr_hint_res["initialSpendModeHint"] and "$11,000/yr" in swr_hint_res["initialSpendModeHint"] and "$67,400/yr" in swr_hint_res["initialSpendModeHint"]
    assert "$100,000/yr custom budget" in swr_hint_res["plannedSpendModeHint"] and "$11,000/yr annualized Big Purchases = $111,000/yr" in swr_hint_res["plannedSpendModeHint"]
    assert "Target FI nest egg:" in swr_hint_res["hint3pct"] and "33.3×" in swr_hint_res["hint3pct"] and "$100,000 budget + $11,000 Big Purchases" in swr_hint_res["hint3pct"]
    assert "50.0×" in swr_hint_res["hint2pct"] and swr_hint_res["hint2pct"] != swr_hint_res["hint3pct"]
    assert "above 0%" in swr_hint_res["hintZeroSwr"]
    assert "Infinity" not in swr_hint_res["hintZeroSwr"] and "NaN" not in swr_hint_res["hintZeroSwr"]

    intraday_res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        await goTab(doc, "settings");
        const sel = doc.getElementById("prof-intraday-poll-interval");
        const badgeEl = doc.getElementById("profile-save-status");
        const ariaDesc = sel ? sel.getAttribute("aria-describedby") : "";
        const optionVals = sel ? Array.from(sel.querySelectorAll("option")).map((o) => o.value) : [];

        // Restore default "1h" first in case prior shard left "15m"
        sel.value = "1h";
        sel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        let dashFetches = 0;
        fetchHook = (url) => {
          if (String(url).includes("/api/dashboard")) dashFetches += 1;
        };

        sel.value = "Manual";
        sel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const badgeAfterManual = badgeEl ? badgeEl.textContent : "";
        const profManual = await (await appFetch("/api/profile")).json();

        await goTab(doc, "overview");
        await doc.flush();
        const dashFetchesAfterTabLeave = dashFetches;
        fetchHook = null;

        process.stdout.write(JSON.stringify({
          ariaDesc,
          optionVals,
          badgeAfterManual,
          savedInterval: profManual.intraday_poll_interval,
          dashFetchesAfterTabLeave,
          httpErrors,
        }));
        """,
    )
    assert intraday_res["httpErrors"] == []
    assert intraday_res["ariaDesc"] == "prof-intraday-poll-hint"
    assert intraday_res["optionVals"] == ["15m", "1h", "Manual"]
    assert intraday_res["savedInterval"] == "Manual"
    assert intraday_res["badgeAfterManual"] == "Saved"
    assert intraday_res["dashFetchesAfterTabLeave"] == 0

    adv_res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        await goTab(doc, "settings");
        const advPanel = doc.getElementById("settings-advanced-assumptions-panel");
        const collapsedByDefault = Boolean(advPanel && !advPanel.open);
        advPanel.querySelector("summary").click();
        await doc.flush();
        const openedPanel = Boolean(advPanel && advPanel.open);

        // Popovers inside Settings & Advanced Settings (Target retirement portfolio removed from Settings)
        const removedFromSettings =
          doc.getElementById("prof-retirement-return-basis") === null &&
          doc.getElementById("btn-retirement-basis-info") === null &&
          doc.getElementById("retirement-basis-settings-popover") === null;
        const popIds = [
          ["btn-bond-cash-info", "bond-cash-assumptions-popover"],
          ["btn-tax-estate-info", "tax-estate-popover"],
          ["btn-optimization-goal-info", "optimization-goal-settings-popover"],
          ["btn-trend-params-info", "trend-params-popover"],
        ];
        const popoversOk =
          removedFromSettings &&
          popIds.every(([btnId, popId]) => {
            const btn = doc.getElementById(btnId);
            const pop = doc.getElementById(popId);
            if (!btn || !pop) return false;
            btn.click();
            const opened = pop.hasAttribute("data-popover-open");
            btn.click();
            const closed = !pop.hasAttribute("data-popover-open");
            return opened && closed;
          });

        const fiSummaryText = doc.getElementById("settings-fixed-income-summary")?.textContent || "";

        // Create a Saved Strategy, select & save it via Projections #retirement-basis-select + #btn-proj-override-save,
        // and verify editing Settings fields preserves user_profile.retirement_return_basis!
        const savedResp = await appFetch("/api/saved-strategies", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: "Settings Sync Strategy",
            sleeves: [
              { ticker: "SPY", target_weight_pct: 50, trend_rule: "none", defensive_ticker: "CASH" },
              { ticker: "BND", target_weight_pct: 50, trend_rule: "none", defensive_ticker: "CASH" },
            ],
          }),
        });
        const savedStrat = await savedResp.json();
        const savedBasisKey = `saved:${savedStrat.id}`;
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();

        await goTab(doc, "projections");
        await doc.flush();
        const projBasisInfoBtn = doc.getElementById("btn-proj-retirement-basis-info");
        const projBasisHelpPop = doc.getElementById("proj-retirement-portfolio-popover");
        let projBasisHelpPopoverOk = false;
        if (projBasisInfoBtn && projBasisHelpPop) {
          projBasisInfoBtn.click();
          const opened = projBasisHelpPop.hasAttribute("data-popover-open");
          projBasisInfoBtn.click();
          const closed = !projBasisHelpPop.hasAttribute("data-popover-open");
          const txt = projBasisHelpPop.textContent || "";
          projBasisHelpPopoverOk =
            opened &&
            closed &&
            txt.includes("Auto (default)") &&
            txt.includes("Target Strategy") &&
            txt.includes("Save to profile");
        }
        const projBasisSel = doc.getElementById("retirement-basis-select");
        const settingsBasisOptionsHtml = projBasisSel?.innerHTML || "";
        projBasisSel.value = savedBasisKey;
        projBasisSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        await doc.flush();
        doc.getElementById("btn-proj-override-save").click();
        await doc.flush();
        const profAfterBasisChange = await (await appFetch("/api/profile")).json();
        const projBasisVal = doc.getElementById("retirement-basis-select")?.value || "";
        const projPopoverText = doc.getElementById("proj-return-basis-popover")?.textContent || "";

        await goTab(doc, "settings");
        await doc.flush();
        if (!doc.getElementById("settings-advanced-assumptions-panel")?.open) {
          doc.getElementById("settings-advanced-assumptions-panel")?.querySelector("summary")?.click();
          await doc.flush();
        }

        // Mutate MC runs, conversions, senior bonus, and slippage
        const advEdits = [
          ["prof-mc-runs", "120"],
          ["prof-slippage-rate", "0.12"],
        ];
        for (const [fid, fval] of advEdits) {
          const el = doc.getElementById(fid);
          el.value = fval;
          el.dispatchEvent(new MiniEvent("input"));
          el.dispatchEvent(new MiniEvent("focusout"));
          await doc.flush();
        }
        const doConvEl = doc.getElementById("prof-do-conversions");
        doConvEl.checked = false;
        doConvEl.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const extBonusEl = doc.getElementById("prof-extend-senior-bonus");
        extBonusEl.checked = true;
        extBonusEl.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        // Switch trend override category & edit MA / SMA / MMA parameters
        const catSel = doc.getElementById("trend-override-category-select");
        catSel.value = "bond-etfs";
        catSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        const trendInputs = [
          ["trend-ma-short", "45"],
          ["trend-ma-long", "190"],
          ["trend-ma-stop", "0.92"],
          ["trend-sma-short", "240"],
          ["trend-sma-long", "240"],
          ["trend-sma-stop", "0.86"],
          ["trend-mma-rf-long", "245"],
          ["trend-mma-b1-short", "60"],
          ["trend-mma-b1-stop", "0.95"],
          ["trend-mma-b1-weight", "30"],
          ["trend-mma-b2-short", "120"],
          ["trend-mma-b2-stop", "0.90"],
          ["trend-mma-b2-weight", "30"],
          ["trend-mma-b3-short", "250"],
          ["trend-mma-b3-stop", "0.85"],
          ["trend-mma-b3-weight", "40"],
        ];
        for (const [tid, tval] of trendInputs) {
          const tel = doc.getElementById(tid);
          tel.value = tval;
          tel.dispatchEvent(new MiniEvent("input"));
          tel.dispatchEvent(new MiniEvent("focusout"));
          await doc.flush();
        }
        const profAfterTrend = await (await appFetch("/api/profile")).json();

        // Reset trend rules to defaults, then clean up saved strategy
        doc.getElementById("btn-reset-trend-defaults").click();
        await doc.flush();
        const profAfterResetTrend = await (await appFetch("/api/profile")).json();
        await appFetch(`/api/saved-strategies/${encodeURIComponent(savedStrat.id)}`, {
          method: "DELETE",
        });

        process.stdout.write(JSON.stringify({
          httpErrors,
          collapsedByDefault,
          openedPanel,
          popoversOk,
          projBasisHelpPopoverOk,
          fiSummaryText,
          savedBasisKey,
          settingsBasisOptionsHtml,
          savedProfileBasis: profAfterBasisChange.retirement_return_basis,
          basisPreservedAfterSettingsEdits: profAfterResetTrend.retirement_return_basis,
          projBasisVal,
          projPopoverText,
          profAfterTrend,
          resetTrendOverrides: profAfterResetTrend.trend_strategy_overrides,
        }));
        """,
    )
    assert adv_res["httpErrors"] == []
    assert adv_res["collapsedByDefault"] is True
    assert adv_res["openedPanel"] is True
    assert adv_res["popoversOk"] is True
    assert adv_res["projBasisHelpPopoverOk"] is True
    assert "^TNX" in adv_res["fiSummaryText"] and "^IRX" in adv_res["fiSummaryText"]
    assert "BND" in adv_res["fiSummaryText"] and "BIL" in adv_res["fiSummaryText"]
    assert adv_res["savedBasisKey"] in adv_res["settingsBasisOptionsHtml"]
    assert "Settings Sync Strategy" in adv_res["settingsBasisOptionsHtml"]
    assert adv_res["savedProfileBasis"] == adv_res["savedBasisKey"]
    assert adv_res["basisPreservedAfterSettingsEdits"] == adv_res["savedBasisKey"]
    assert adv_res["projBasisVal"] == adv_res["savedBasisKey"]
    assert "total-return basis" in adv_res["projPopoverText"]
    assert "^TNX" in adv_res["projPopoverText"] and "^IRX" in adv_res["projPopoverText"]
    pt = adv_res["profAfterTrend"]
    assert "bond_real_return_pct" not in pt
    assert "cash_real_return_pct" not in pt
    assert pt["mc_runs"] == 120
    assert pt["slippage_rate_pct"] == pytest.approx(0.12)
    assert pt["do_conversions"] is False
    assert pt["extend_senior_bonus"] is True
    assert "bond-etfs" in pt["trend_strategy_overrides"]
    assert pt["trend_strategy_overrides"]["bond-etfs"]["STRATEGY_MA"][0]["ma_short"] == 45
    assert adv_res["resetTrendOverrides"] == {}


def test_settings_categories_polling_archive_picker_and_backup_restore(
    live_gui_server: str, tmp_path: Path
):
    """
    Exercises `#settings` Import/Category buttons, `#spending-categories-settings-card` CRUD,
    `#market-poll-select` + `#projection-poll-select`, `#btn-export-backup-json`,
    `#archive-preview-dialog` selective import flow, and standard `ebenezer_backup_v1` `.json` restore.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, downloads, httpErrors } = await bootAppPage();
        const checks = {};

        await goTab(doc, "settings");
        const sfSwitchSettings = doc.getElementById("prof-enable-simplefin");
        if (!sfSwitchSettings.checked) {
          sfSwitchSettings.checked = true;
          sfSwitchSettings.dispatchEvent(new MiniEvent("change"));
          await doc.flush();
        }
        doc.getElementById("btn-settings-simplefin").click();
        await doc.flush();
        checks.settingsOpenedSimplefin = doc.getElementById("simplefin-dialog").open === true;
        doc.querySelector('#simplefin-dialog [data-close-dialog]').click();
        await doc.flush();

        // Exercise Datafile Manager controls (`#btn-datafile-new`, `#btn-datafile-duplicate`, `#btn-datafile-rename`, `#btn-datafile-delete`, `#settings-datafile-select`, `#app-bar-datafile-select`)
        doc.getElementById("btn-datafile-new").click();
        await doc.flush();
        checks.datafileManageOpened = doc.getElementById("datafile-manage-dialog").open === true;
        doc.getElementById("btn-cancel-datafile-manage").click();
        await doc.flush();
        checks.datafileManageCanceled = doc.getElementById("datafile-manage-dialog").open === false;
        doc.getElementById("btn-datafile-new").click();
        await doc.flush();
        doc.querySelector('#datafile-manage-dialog [data-close-dialog]').click();
        await doc.flush();
        checks.datafileManageClosedIcon = doc.getElementById("datafile-manage-dialog").open === false;

        doc.getElementById("btn-datafile-duplicate").click();
        await doc.flush();
        doc.getElementById("datafile-manage-name-input").value = "Sandbox Copy";
        submitFormElement(doc.getElementById("datafile-manage-form"));
        await doc.flush();
        const sandboxSlug = doc.getElementById("settings-datafile-select").value;
        checks.datafileDuplicatedAndSwitched =
          sandboxSlug !== "my_household" &&
          doc.getElementById("app-bar-datafile-select").value === sandboxSlug;

        doc.getElementById("btn-datafile-rename").click();
        await doc.flush();
        doc.getElementById("datafile-manage-name-input").value = "Renamed Sandbox";
        submitFormElement(doc.getElementById("datafile-manage-form"));
        await doc.flush();
        checks.datafileRenamed =
          doc.getElementById("freshness-datafile-name").textContent === "Renamed Sandbox";

        // Switch via App Bar `#app-bar-datafile-select` -> `my_household`, then via `#settings-datafile-select` -> `sandboxSlug`, then delete it
        const appBarDfSel = doc.getElementById("app-bar-datafile-select");
        appBarDfSel.value = "my_household";
        appBarDfSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.switchedViaAppBarSelect = doc.getElementById("settings-datafile-select").value === "my_household";

        const settingsDfSel = doc.getElementById("settings-datafile-select");
        settingsDfSel.value = sandboxSlug;
        settingsDfSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.switchedViaSettingsSelect = doc.getElementById("app-bar-datafile-select").value === sandboxSlug;

        doc.getElementById("btn-datafile-delete").click();
        await new Promise((r) => setTimeout(r, 10));
        doc.getElementById("btn-confirm-delete-entity").click();
        await doc.flush();
        checks.datafileDeletedBackToPrimary = doc.getElementById("settings-datafile-select").value === "my_household";

        // Exercise Guided Program Migration (`#btn-settings-program-import` -> `#program-migration-dialog` -> Quicken CSV into new file -> switch back)
        doc.getElementById("btn-settings-program-import").click();
        await doc.flush();
        checks.programMigrationOpened = doc.getElementById("program-migration-dialog").open === true;
        doc.querySelector('[data-program-guide="quicken_win"]').click();
        checks.programGuideSwitched = doc.getElementById("program-migration-guide-box").textContent.includes("Windows");
        doc.querySelector('#program-migration-dialog [data-close-dialog]').click();
        await doc.flush();
        checks.programMigrationClosedIcon = doc.getElementById("program-migration-dialog").open === false;

        doc.getElementById("btn-settings-program-import").click();
        await doc.flush();
        doc.getElementById("program-migration-mode").value = "new_file";
        doc.getElementById("program-migration-mode").dispatchEvent(new MiniEvent("change"));
        doc.getElementById("program-migration-new-name").value = "Quicken Migrated File";
        const qCsv = [
          "Date,Payee,Category,Amount,Account",
          "2026-02-01,Shell Station,Auto: Fuel,-54.25,Quicken Checking",
          "2026-02-02,City Gas,Bills: Gas,-92.00,Quicken Checking",
        ].join("\n");
        doc.getElementById("program-migration-file").files = [
          new File([qCsv], "quicken_export.csv", { type: "text/csv" })
        ];
        submitFormElement(doc.getElementById("program-migration-form"));
        await doc.flush();
        checks.quickenPreviewOpenedArchiveDialog =
          doc.getElementById("archive-preview-dialog").open === true &&
          doc.getElementById("archive-preview-summary").textContent.includes("Quicken Migrated File");
        doc.getElementById("btn-confirm-md-import").click();
        await doc.flush();
        const quickenFileSlug = doc.getElementById("settings-datafile-select").value;
        checks.quickenImportedIntoNewDatafile = quickenFileSlug !== "my_household";

        // Exercise Category Consolidation (`#btn-dialog-consolidate-categories` and `#btn-settings-consolidate-categories` -> `#category-consolidate-dialog`)
        doc.getElementById("btn-sankey-manage-categories")?.click();
        if (!doc.getElementById("category-rules-dialog").open) {
          await goTab(doc, "overview");
          doc.getElementById("btn-sankey-manage-categories").click();
          await doc.flush();
        }
        doc.getElementById("btn-dialog-consolidate-categories").click();
        await doc.flush();
        checks.consolidateOpenedFromRulesDialog = doc.getElementById("category-consolidate-dialog").open === true;
        doc.querySelector('#category-consolidate-dialog [data-close-dialog]').click();
        await doc.flush();
        if (doc.getElementById("category-rules-dialog").open) {
          doc.querySelector('#category-rules-dialog [data-close-dialog]').click();
          await doc.flush();
        }
        await goTab(doc, "settings");
        doc.getElementById("btn-settings-consolidate-categories").click();
        await doc.flush();
        const consChk = doc.querySelector("input[data-consolidate-select]");
        const consSel = doc.querySelector("select[data-consolidate-target]");
        checks.consolidatePreviewPopulated = Boolean(consChk && consSel);
        if (consSel) {
          consSel.value = "auto";
          consSel.dispatchEvent(new MiniEvent("change"));
        }
        doc.getElementById("consolidate-backup-checkbox").checked = false;
        submitFormElement(doc.getElementById("category-consolidate-form"));
        await doc.flush();
        checks.categoriesConsolidatedCleanly =
          doc.getElementById("category-consolidate-dialog").open === false &&
          doc.getElementById("ui-notice-banner").textContent.includes("Consolidated");

        // Switch back to `my_household` and clean up `quickenFileSlug` so remaining backup/restore checks run on `my_household`
        doc.getElementById("settings-datafile-select").value = "my_household";
        doc.getElementById("settings-datafile-select").dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        // Exercise dedicated Settings "Categories, Tax Schedules & Budget Caps" card (add, rename/tax-group/cap save, income cap disable, delete-reassign)
        doc.getElementById("new-category-name-input").value = "Hobby Gear";
        doc.getElementById("new-category-tier-select").value = "discretionary";
        doc.getElementById("new-category-tax-group-select").value = "none";
        doc.getElementById("new-category-cap-input").value = "900";
        submitFormElement(doc.getElementById("settings-category-add-form"));
        await doc.flush();
        const addedCatRow = doc.querySelector('[data-settings-cat-row="hobby_gear"]');
        checks.settingsCategoryAdded = Boolean(addedCatRow);

        // Switching `#new-category-tier-select` to an Income flow group disables `#new-category-cap-input` in place
        const addTierSel = doc.getElementById("new-category-tier-select");
        const addCapInp = doc.getElementById("new-category-cap-input");
        addTierSel.value = "earned_income";
        addTierSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        checks.settingsIncomeDisablesNewCapInPlace = addCapInp.disabled === true && addCapInp.value === "";
        addTierSel.value = "discretionary";
        addTierSel.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        checks.settingsSpendingReenablesNewCap = addCapInp.disabled === false;

        if (addedCatRow) {
          addedCatRow.querySelector('[data-settings-cat-key]').value = "craft_gear";
          addedCatRow.querySelector('[data-settings-cat-tier]').value = "essential";
          addedCatRow.querySelector('[data-settings-cat-tax-group]').value = "sched_c_business";
          addedCatRow.querySelector('[data-settings-cat-max]').value = "1200";
          addedCatRow.querySelector('[data-save-category]').click();
          await doc.flush();
        }
        const renamedCatRow = doc.querySelector('[data-settings-cat-row="craft_gear"]');
        checks.settingsCategoryRenamedAndUpdated = Boolean(
          renamedCatRow &&
            renamedCatRow.querySelector('[data-settings-cat-tier]').value === "essential" &&
            renamedCatRow.querySelector('[data-settings-cat-tax-group]').value === "sched_c_business" &&
            renamedCatRow.querySelector('[data-settings-cat-max]').value === "1200"
        );
        checks.settingsSystemCategoriesAccordionRendered =
          doc.querySelectorAll("#settings-system-categories-tbody [data-system-cat-row]").length === 17;

        if (renamedCatRow) {
          renamedCatRow.querySelector('[data-delete-category]').click();
          await doc.flush();
          checks.settingsCategoryDeleteModalOpened = doc.getElementById("category-delete-dialog").open === true;
          doc.getElementById("btn-cancel-delete-category").click();
          await doc.flush();
          checks.settingsCategoryDeleteCanceledViaBtn = doc.getElementById("category-delete-dialog").open === false;
          renamedCatRow.querySelector('[data-delete-category]').click();
          await doc.flush();
          doc.querySelector('#category-delete-dialog [data-close-dialog]').click();
          await doc.flush();
          checks.settingsCategoryDeleteClosedViaIcon = doc.getElementById("category-delete-dialog").open === false;
          renamedCatRow.querySelector('[data-delete-category]').click();
          await doc.flush();
          submitFormElement(doc.getElementById("category-delete-form"));
          await doc.flush();
          checks.settingsCategoryDeleted = doc.querySelector('[data-settings-cat-row="craft_gear"]') === null;
        }

        doc.getElementById("market-poll-select").value = "Daily";
        doc.getElementById("market-poll-select").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.dailyUpdateTimeShownForDaily =
          doc.getElementById("daily-update-time-wrap").hidden === false &&
          doc.getElementById("daily-update-time-input").disabled === false;
        const dailyTimeInp = doc.getElementById("daily-update-time-input");
        dailyTimeInp.value = "17:15";
        dailyTimeInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const profAfterTime = await (await appFetch("/api/profile")).json();
        checks.dailyUpdateTimeSaved = profAfterTime.daily_update_time === "17:15";

        const userTzSel = doc.getElementById("prof-user-timezone");
        userTzSel.value = "America/Denver";
        userTzSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const profAfterTz = await (await appFetch("/api/profile")).json();
        checks.userTimezoneSaved = profAfterTz.user_timezone === "America/Denver";
        userTzSel.value = "America/New_York";
        userTzSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        doc.getElementById("market-poll-select").value = "Manual";
        doc.getElementById("market-poll-select").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.dailyUpdateTimeHiddenOtherwise =
          doc.getElementById("daily-update-time-wrap").hidden === false &&
          doc.getElementById("daily-update-time-input").disabled === true;
        doc.getElementById("projection-poll-select").value = "With Market Poll";
        doc.getElementById("projection-poll-select").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const profAfterPoll = await (await appFetch("/api/profile")).json();
        checks.pollSelectsMutated =
          doc.querySelector('[data-widget-id="sync_and_polling_status"]') === null &&
          profAfterPoll.market_poll_interval === "Manual" &&
          profAfterPoll.projection_poll_interval === "With Market Poll";

        // Exercise single `#btn-download-and-update-all` button (chains market-data + portfolio refresh)
        const refreshEndpoints = [];
        fetchHook = async (urlStr, opts) => {
          if (opts && opts.method === "POST" && (String(urlStr).includes("/api/market-data/refresh") || String(urlStr).includes("/api/portfolio/refresh"))) {
            refreshEndpoints.push(String(urlStr));
          }
        };
        doc.getElementById("btn-download-and-update-all").click();
        await doc.flush();
        const noticeAfterFullUpdate = doc.getElementById("ui-notice-banner").textContent;
        fetchHook = null;
        checks.downloadAndUpdateAllTriggered =
          refreshEndpoints.length === 2 &&
          refreshEndpoints[0].includes("/api/market-data/refresh") &&
          refreshEndpoints[1].includes("/api/portfolio/refresh") &&
          noticeAfterFullUpdate.includes("Downloaded market data");

        const syntheticMdJson = {
          metadata: { app: "Moneydance" },
          all_items: [
            { obj_type: "curr", id: "USD", currid: "USD", type: "c", dec: "2", isbase: "y", rrate: "1.0" },
            { obj_type: "acct", id: "root", type: "r", name: "Root", currid: "USD" },
            { obj_type: "acct", id: "chk1", type: "b", parentid: "root", name: "Primary Bank", currid: "USD", sbal: "500000" },
            { obj_type: "acct", id: "cc1", type: "c", parentid: "root", name: "Rewards Visa", currid: "USD", sbal: "0" },
            { obj_type: "acct", id: "closed1", type: "b", parentid: "root", name: "Old Closed Bank", currid: "USD", is_inactive: "y" },
            { obj_type: "acct", id: "hide1", type: "v", parentid: "root", name: "Archived IRA", currid: "USD", hide: "yes" },
            { obj_type: "acct", id: "cat_groc", type: "e", parentid: "root", name: "Groceries", currid: "USD" },
            {
              obj_type: "txn", id: "t1", acctid: "cc1", dt: "20260310", desc: "Neighborhood Market", stat: "X",
              "0.acctid": "cat_groc", "0.pamt": "-14500", "0.samt": "14500"
            }
          ]
        };

        const jsonImportInp = doc.getElementById("backup-json-import-input");
        jsonImportInp.files = [new File([JSON.stringify(syntheticMdJson)], "md.json", { type: "application/json" })];
        jsonImportInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.archivePreviewOpened =
          doc.getElementById("archive-preview-dialog").open === true &&
          doc.getElementById("archive-preview-summary").textContent.includes("Found 4 archive accounts");

        doc.getElementById("btn-md-select-all").click();
        checks.mdSelectAllCount = doc.getElementById("md-preview-selected-count").textContent.includes("4 of 4");
        doc.getElementById("btn-md-select-none").click();
        checks.mdClearDisabledConfirm = doc.getElementById("btn-confirm-md-import").disabled === true;
        doc.getElementById("btn-md-select-active").click();
        checks.mdActiveOnlyCount = doc.getElementById("md-preview-selected-count").textContent.includes("2 of 4");

        const mdSearch = doc.getElementById("md-preview-search");
        mdSearch.value = "Archived";
        mdSearch.dispatchEvent(new MiniEvent("input"));
        const archChk = doc.querySelector('[data-md-select="hide1"]');
        archChk.checked = true;
        archChk.dispatchEvent(new MiniEvent("change"));
        const archType = doc.querySelector('[data-md-type="hide1"]');
        archType.value = "traditional";
        archType.dispatchEvent(new MiniEvent("change"));
        const archOwner = doc.querySelector('[data-md-owner="hide1"]');
        archOwner.value = "person_2";
        archOwner.dispatchEvent(new MiniEvent("change"));
        const archClosed = doc.querySelector('[data-md-closed="hide1"]');
        archClosed.checked = true;
        archClosed.dispatchEvent(new MiniEvent("change"));

        doc.getElementById("btn-cancel-md-import").click();
        await doc.flush();

        jsonImportInp.files = [new File([JSON.stringify(syntheticMdJson)], "md.json", { type: "application/json" })];
        jsonImportInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.querySelector('[data-md-select="hide1"]').checked = true;
        doc.querySelector('[data-md-select="hide1"]').dispatchEvent(new MiniEvent("change"));
        doc.querySelector('[data-md-type="hide1"]').value = "traditional";
        doc.querySelector('[data-md-type="hide1"]').dispatchEvent(new MiniEvent("change"));
        doc.querySelector('[data-md-owner="hide1"]').value = "person_2";
        doc.querySelector('[data-md-owner="hide1"]').dispatchEvent(new MiniEvent("change"));
        doc.querySelector('[data-md-closed="hide1"]').checked = true;
        doc.querySelector('[data-md-closed="hide1"]').dispatchEvent(new MiniEvent("change"));
        doc.getElementById("btn-confirm-md-import").click();
        await doc.flush();
        checks.mdConfirmedImportCount = doc.getElementById("ui-notice-banner").textContent.includes("Imported 3 accounts");

        // Exercise `#btn-load-demo-data` -> `#sample-picker-dialog` (Cancel, Close icon, and 2 distinct scenarios + 1-click switch)
        const samplePickerDlg = doc.getElementById("sample-picker-dialog");
        const prevDfBeforePicker = doc.getElementById("app-bar-datafile-select").value;
        doc.getElementById("btn-load-demo-data").click();
        await doc.flush();
        checks.samplePickerOpenedWithSixCards =
          samplePickerDlg.open === true &&
          samplePickerDlg.querySelectorAll("[data-select-sample]").length === 6;

        doc.getElementById("btn-cancel-sample-picker").click();
        await doc.flush();
        checks.samplePickerCancelNonMutating =
          samplePickerDlg.open === false &&
          samplePickerDlg.returnValue === "" &&
          doc.getElementById("app-bar-datafile-select").value === prevDfBeforePicker;

        doc.getElementById("btn-load-demo-data").click();
        await doc.flush();
        doc.getElementById("btn-close-sample-picker").click();
        await doc.flush();
        checks.samplePickerCloseIconWorked = samplePickerDlg.open === false;

        doc.getElementById("btn-load-demo-data").click();
        await doc.flush();
        samplePickerDlg.querySelector('[data-select-sample="starter_debt_paydown"]').click();
        await doc.flush();
        checks.samplePickerLoadedStarterScenario =
          samplePickerDlg.open === false &&
          doc.getElementById("ui-notice-banner").textContent.includes("Opened Demo: Starter & Debt data file") &&
          doc.getElementById("app-bar-datafile-select").value === "demo_starter_debt_paydown";

        doc.getElementById("btn-load-demo-data").click();
        await doc.flush();
        samplePickerDlg.querySelector('[data-select-sample="demo_data"]').click();
        await doc.flush();
        checks.settingsLoadDemoTriggered =
          doc.getElementById("ui-notice-banner").textContent.includes("Opened Demo: Mid-Career Family data file") &&
          doc.getElementById("app-bar-datafile-select").value === "demo_household";

        const topDfSel = doc.getElementById("app-bar-datafile-select");
        topDfSel.value = "demo_starter_debt_paydown";
        topDfSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.topBarSwitchedBetweenScenarios =
          doc.getElementById("app-bar-datafile-select").value === "demo_starter_debt_paydown";

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )

    assert res["httpErrors"] == []
    for k, val in res["checks"].items():
        assert val is True, f"Check {k!r} failed: got {val!r}"


def test_settings_import_backup_card_contains_zero_category_controls_or_copy(
    live_gui_server: str, tmp_path: Path
):
    """
    Verifies rendered `#settings` DOM so the "Data Files, Backups & Portability" card
    contains NEITHER "categories" NOR "btn-settings-manage-categories", while a dedicated
    "Spending Categories & Budget Caps" `<article class="widget-card">` exists on `#settings`.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, nav, downloads, httpErrors } = await bootAppPage();
        await goTab(doc, "settings");
        const extCard = doc.getElementById("external-sources-settings-card");
        const importCard = doc.getElementById("import-backup-settings-card");
        const catCard = doc.getElementById("spending-categories-settings-card");
        const importText = (importCard ? importCard.textContent : "").toLowerCase();
        const importHtml = importCard ? importCard.innerHTML : "";
        const catText = catCard ? catCard.textContent : "";

        const portInfoBtn = doc.getElementById("btn-data-portability-info");
        const portPop = doc.getElementById("data-portability-popover");
        portInfoBtn.click();
        const portPopOpened = Boolean(portPop && portPop.hasAttribute("data-popover-open"));
        doc.getElementById("btn-copy-exit-converter-prompt").click();
        await doc.flush();
        const copiedExitPrompt = String(nav.clipboard.copiedText || "");
        portInfoBtn.click();
        const portPopClosed = Boolean(portPop && !portPop.hasAttribute("data-popover-open"));

        const dlBefore = downloads.length;
        let requestedHoldingsUrl = "";
        const origDl = win.WC.api.downloadCsv;
        win.WC.api.downloadCsv = async (url, fname) => {
          requestedHoldingsUrl = String(url || "");
          return origDl(url, fname);
        };
        doc.getElementById("btn-settings-export-holdings-csv").click();
        await doc.flush();
        win.WC.api.downloadCsv = origDl;
        const holdingsDownloaded = downloads.length === dlBefore + 1;

        process.stdout.write(JSON.stringify({
          httpErrors,
          hasImportCard: Boolean(importCard),
          hasCatCard: Boolean(catCard),
          importHasCategoriesWord: importText.includes("categories") || importText.includes("category"),
          importHasManageBtn: importHtml.includes("btn-settings-manage-categories") || Boolean(doc.getElementById("btn-settings-manage-categories")),
          importHasLegacyCsvOrOfxBtn: Boolean(
            importHtml.includes("btn-settings-import-csv") || importHtml.includes("btn-settings-import-ofx")
          ),
          toggleStartingEstimatesRemoved: doc.getElementById("btn-toggle-starting-estimates") === null,
          simplefinInsideExternalCard: Boolean(
            extCard &&
            extCard.querySelector("#btn-settings-simplefin") &&
            extCard.querySelector("#settings-simplefin-disabled-hint") &&
            importCard &&
            !importCard.querySelector("#btn-settings-simplefin")
          ),
          hasThreeDataSubcards: Boolean(
            importCard &&
            importCard.querySelector("#settings-active-datafile-fieldset") &&
            importCard.querySelector("#settings-backups-export-fieldset") &&
            importCard.querySelector("#settings-import-restore-fieldset")
          ),
          portPopOpened,
          portPopClosed,
          exitPromptValid:
            copiedExitPrompt.startsWith("ACTION BEFORE SENDING:") &&
            copiedExitPrompt.includes("<SELECT TARGET APP") &&
            !copiedExitPrompt.includes("Target format: Monarch Money CSV") &&
            copiedExitPrompt.includes("DO NOT paste") &&
            copiedExitPrompt.includes("ebenezer_backup_v1") &&
            copiedExitPrompt.includes("Account_Type") &&
            copiedExitPrompt.includes("Transfer_Account"),
          requestedHoldingsUrl,
          holdingsDownloaded,
          catCardHasTitle: catText.includes("Categories, Tax Schedules & Budget Caps"),
          catCardExplainsMacroGrouping:
            catText.includes("Parent: Subcategory") &&
            catText.includes("Quicken") &&
            catText.includes("Moneydance") &&
            catText.includes("Flow Group") &&
            catText.includes("Tax Schedule / Form"),
        }));
        """,
    )
    assert res["httpErrors"] == []
    assert res["hasImportCard"] is True
    assert res["hasCatCard"] is True
    assert res["importHasCategoriesWord"] is False
    assert res["importHasManageBtn"] is False
    assert res["importHasLegacyCsvOrOfxBtn"] is False
    assert res["toggleStartingEstimatesRemoved"] is True
    assert res["simplefinInsideExternalCard"] is True
    assert res["hasThreeDataSubcards"] is True
    assert res["portPopOpened"] is True
    assert res["portPopClosed"] is True
    assert res["exitPromptValid"] is True
    assert res["requestedHoldingsUrl"] == "/api/export/positions.csv"
    assert res["holdingsDownloaded"] is True
    assert res["catCardHasTitle"] is True
    assert res["catCardExplainsMacroGrouping"] is True


def test_gui_controls_csv_exports_and_simplefin_mapping(
    live_gui_server: str, tmp_path: Path
):
    """
    Exercises interactive Settings, CSV export, Stage 5 RMD, and SimpleFIN mapping controls end-to-end:
    1. Blank datafile `#unconfigured-profile-banner` + `#btn-unconfigured-goto-settings` -> hides once profile saved.
    2. Settings 51-state `<select id="prof-state">` auto-updating `#prof-state-tax` ONLY on user change,
       toggling `#prof-state-tax-hint` on `IL`/`PA`/`IA`/`MS`, and preserving custom `#prof-state-tax` on reload.
    3. Account modal `#acct-add-is-employer-plan` conditional visibility (only non-inherited `traditional`/`roth`),
       persisting `is_employer_plan`, and rendering `X.XX% APY` badge on cash/checking/savings accounts.
    4. All 4 CSV export buttons (`#btn-settings-export-transactions-csv`, `#btn-register-export-csv`,
       `#btn-export-positions-csv`, `#btn-export-projections-csv`) downloading UTF-8 CSV blobs.
    5. Stage 5 `[data-rmd-tax-mode]` (`Tax-Optimized` | `No-Conversion`) pill toggle + per-owner YTD RMD progress.
    6. SimpleFIN `#btn-simplefin-preview` -> `select[data-sfin-map-id]` multi-account mapping -> mapped import ->
       `#simplefin-saved-banner` + `#btn-simplefin-disconnect`.
    """
    cur_yr = time.gmtime().tm_year
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const {{ doc, win, downloads, httpErrors }} = await bootAppPage();
        const curYr = {cur_yr};
        const checks = {{}};

        // 1. Switch to Demo Household first (prev_slug === "demo_household" -> seed_prof = None)
        //    so creating a new datafile yields a genuinely unconfigured profile (profile_configured === false)
        await appFetch("/api/datafiles/load-demo", {{ method: "POST" }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await doc.flush();
        await goTab(doc, "settings");
        doc.getElementById("btn-datafile-new").click();
        await doc.flush();
        doc.getElementById("datafile-manage-name-input").value = "Blank Banner Check";
        await submitFormElement(doc.getElementById("datafile-manage-form"), doc.getElementById("btn-submit-datafile-manage"));
        await doc.flush();

        await goTab(doc, "projections");
        const unconfBanner = doc.getElementById("unconfigured-profile-banner");
        checks.unconfiguredBannerVisibleOnBlank = Boolean(unconfBanner && unconfBanner.hidden === false);
        doc.getElementById("btn-unconfigured-goto-settings").click();
        await doc.flush();
        checks.unconfiguredBtnNavigatedToSettings =
          doc.getElementById("app-tab-settings").getAttribute("aria-selected") === "true";

        // 2. State <select> auto-fills #prof-state-tax on user change & toggles #prof-state-tax-hint for IL/PA
        const stateSel = doc.getElementById("prof-state");
        const stateTaxInp = doc.getElementById("prof-state-tax");
        const stateHint = doc.getElementById("prof-state-tax-hint");
        checks.stateSelectHas51Options = stateSel.tagName === "SELECT" && stateSel.querySelectorAll("option").length === 51;
        stateSel.value = "IL";
        stateSel.dispatchEvent(new MiniEvent("input"));
        stateSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.illinoisAutoFilledAndHintShown =
          stateTaxInp.value === "4.95" && stateHint.hidden === false;

        // Custom override 0% on IL is NOT clobbered on reload
        stateTaxInp.value = "0";
        stateTaxInp.dispatchEvent(new MiniEvent("input"));
        stateTaxInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await doc.flush();
        checks.customStateTaxPreservedOnReload =
          doc.getElementById("prof-state").value === "IL" &&
          Number(doc.getElementById("prof-state-tax").value) === 0;

        await goTab(doc, "projections");
        checks.unconfiguredBannerHiddenAfterSave =
          doc.getElementById("unconfigured-profile-banner")?.hidden === true;

        // 3. Account modal #acct-add-is-employer-plan + APY badge on savings account
        await goTab(doc, "accounts");
        doc.querySelector('[data-open-dialog="account-add-dialog"]').click();
        await doc.flush();
        const empWrap = doc.getElementById("acct-add-employer-plan-wrap");
        const empChk = doc.getElementById("acct-add-is-employer-plan");
        checks.empHiddenOnChecking = empWrap.hidden === true;

        doc.getElementById("acct-add-name").value = "High Yield Savings";
        doc.getElementById("acct-add-type").value = "savings";
        doc.getElementById("acct-add-type").dispatchEvent(new MiniEvent("change"));
        doc.getElementById("acct-add-apy").value = "4.5";
        await submitFormElement(doc.querySelector(".inline-add-account-form"), doc.getElementById("btn-submit-account-dialog"));
        await doc.flush();
        checks.apyBadgeRendered = doc.getElementById("register-accounts-tbody").textContent.includes("4.50% APY");

        doc.querySelector('[data-open-dialog="account-add-dialog"]').click();
        await doc.flush();
        doc.getElementById("acct-add-type").value = "traditional";
        doc.getElementById("acct-add-type").dispatchEvent(new MiniEvent("change"));
        checks.empVisibleOnTrad = empWrap.hidden === false;
        empChk.checked = true;
        doc.getElementById("acct-add-is-inherited").checked = true;
        doc.getElementById("acct-add-is-inherited").dispatchEvent(new MiniEvent("change"));
        checks.empHiddenAndUncheckedWhenInherited = empWrap.hidden === true && empChk.checked === false;
        doc.getElementById("acct-add-is-inherited").checked = false;
        doc.getElementById("acct-add-is-inherited").dispatchEvent(new MiniEvent("change"));
        empChk.checked = true;
        doc.getElementById("acct-add-name").value = "Current 401(k)";
        await submitFormElement(doc.querySelector(".inline-add-account-form"), doc.getElementById("btn-submit-account-dialog"));
        await doc.flush();
        const acctsNow = await (await appFetch("/api/accounts")).json();
        const k401Acct = acctsNow.find((a) => a.name === "Current 401(k)");
        const savAcct = acctsNow.find((a) => a.name === "High Yield Savings");
        checks.empFlagPersisted = Boolean(k401Acct && k401Acct.is_employer_plan === true);

        // 4. Stage 5 [data-rmd-tax-mode] pill toggle & per-owner YTD RMD progress
        await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            account_id: k401Acct.id,
            tx_type: "opening_cash",
            posted_date: `${{curYr - 1}}-12-15`,
            payee: "Opening 401k",
            amount: 400000,
          }}),
        }});
        await appFetch("/api/profile", {{
          method: "PATCH",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            birth_year: curYr - 75,
            is_retired: true,
            retirement_age: 65,
            stage_override: 5,
            enable_simplefin: true,
          }}),
        }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await doc.flush();
        await goTab(doc, "projections");
        const progText = doc.getElementById("ytd-tax-action-tracker")?.textContent || "";
        checks.stage5OwnerRmdProgressRendered = progText.includes("withdrawn YTD of") && progText.includes("required");
        const noConvPill = doc.querySelector('[data-rmd-tax-mode="no_conversions"]');
        noConvPill.click();
        await doc.flush();
        checks.stage5RmdPillToggled =
          doc.querySelector('[data-rmd-tax-mode="no_conversions"]')?.getAttribute("aria-pressed") === "true";

        // 5. All 4 CSV export buttons trigger Blob downloads
        const dlBefore = downloads.length;
        doc.getElementById("btn-export-projections-csv").click();
        await doc.flush();
        await goTab(doc, "portfolios");
        doc.getElementById("btn-export-positions-csv").click();
        await doc.flush();
        await goTab(doc, "accounts");
        doc.getElementById("btn-register-export-csv").click();
        await doc.flush();
        await goTab(doc, "settings");
        doc.getElementById("btn-settings-export-transactions-csv").click();
        await doc.flush();
        checks.allFourCsvButtonsDownloaded = downloads.length - dlBefore === 4;

        // 6. SimpleFIN status hints, Data status popover states, preview warnings, mapped import, refresh toasts & disconnect
        const sfStatusHint = doc.getElementById("settings-simplefin-status-hint");
        const sfDisabledHint = doc.getElementById("settings-simplefin-disabled-hint");
        const freshSfStatus = doc.getElementById("freshness-simplefin-status");
        checks.sfinStatusNotConnectedWhenEnabled =
          sfDisabledHint.hidden === true &&
          sfStatusHint.hidden === false &&
          sfStatusHint.textContent.includes("Not connected yet") &&
          freshSfStatus.textContent === "Enabled (not connected)";

        doc.getElementById("btn-settings-simplefin").click();
        await doc.flush();
        doc.getElementById("simplefin-token").value = "https://gui_u:gui_pw@beta-bridge.simplefin.org/simplefin";
        const sfinMock = {{
          errors: ["Re-authenticate institution connection in SimpleFIN Bridge"],
          accounts: [
            {{
              id: "gui-sfin-sav",
              name: "Online Savings",
              org: {{ name: "Ally" }},
              balance: "1234.56",
              "balance-date": Math.floor(Date.now() / 1000),
              transactions: [
                {{
                  id: "gui-sfin-tx-1",
                  posted: Math.floor(Date.now() / 1000),
                  amount: "55.00",
                  description: "INTEREST PAYMENT",
                }},
              ],
            }},
          ],
        }};
        fetchHook = async (urlStr, opts) => {{
          if (
            (String(urlStr).includes("/api/transactions/preview-simplefin") ||
              String(urlStr).includes("/api/transactions/import-simplefin")) &&
            opts &&
            opts.body
          ) {{
            const b = JSON.parse(opts.body);
            b.mock_payload = sfinMock;
            opts.body = JSON.stringify(b);
          }}
        }};
        doc.getElementById("btn-simplefin-preview").click();
        await doc.flush();
        const mapSel = doc.querySelector('select[data-sfin-map-id="gui-sfin-sav"]');
        const prevWarnsEl = doc.getElementById("simplefin-preview-warnings");
        checks.sfinPreviewRenderedAndSavedBannerShown =
          Boolean(mapSel) &&
          doc.getElementById("simplefin-saved-banner").hidden === false &&
          Boolean(prevWarnsEl && prevWarnsEl.textContent.includes("Re-authenticate institution connection")) &&
          sfStatusHint.textContent.includes("Token saved") &&
          freshSfStatus.textContent === "Token saved (map accounts)";
        mapSel.value = String(savAcct.id);
        mapSel.dispatchEvent(new MiniEvent("change"));
        await submitFormElement(doc.querySelector(".inline-simplefin-form"));
        await doc.flush();
        fetchHook = null;

        const pullToastText = doc.getElementById("ui-notice-banner")?.textContent || "";
        checks.sfinPullToastIncludesCountAndWarning =
          pullToastText.includes("Bank pull complete (1 imported)") &&
          pullToastText.includes("Note: Re-authenticate institution connection");
        checks.sfinConnectedStatusAfterMapping =
          sfStatusHint.textContent.includes("Connected (1 mapped account)") &&
          freshSfStatus.textContent === "Connected (1 account)";

        win.WC.ui.notifyMarketRefreshResult(
          {{ simplefin_result: {{ imported_count: 2, warnings: ["Reconnect card feed"] }} }},
          "Refreshed market prices and projections."
        );
        const refreshWarnToast = doc.getElementById("ui-notice-banner")?.textContent || "";
        win.WC.ui.notifyMarketRefreshResult(
          {{ simplefin: {{ imported_count: 0, warnings: [] }} }},
          "Refreshed market prices and projections."
        );
        const refreshCleanToast = doc.getElementById("ui-notice-banner")?.textContent || "";
        checks.sfinNotifyMarketRefreshToasts =
          refreshWarnToast.includes("Refreshed market prices and projections.") &&
          refreshWarnToast.includes("SimpleFIN: 2 entries imported.") &&
          refreshWarnToast.includes("SimpleFIN notice: Reconnect card feed") &&
          refreshCleanToast === "Refreshed market prices and projections. SimpleFIN synced.";

        const savTxsResp = await (await appFetch(`/api/transactions?account_id=${{savAcct.id}}`)).json();
        const savTxs = savTxsResp.transactions || savTxsResp;
        checks.sfinMappedImportSucceeded = savTxs.some((t) => t.payee === "INTEREST PAYMENT");

        doc.getElementById("btn-settings-simplefin").click();
        await doc.flush();
        doc.getElementById("btn-simplefin-disconnect").click();
        await doc.flush();
        checks.sfinDisconnectedCleanly =
          doc.getElementById("simplefin-saved-banner").hidden === true &&
          sfStatusHint.textContent.includes("Not connected yet") &&
          freshSfStatus.textContent === "Enabled (not connected)";

        const sfCheckbox = doc.getElementById("prof-enable-simplefin");
        sfCheckbox.checked = false;
        sfCheckbox.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.sfinDisabledHidesStatusHint =
          sfDisabledHint.hidden === false &&
          sfStatusHint.hidden === true &&
          freshSfStatus.textContent === "Disabled in Settings";

        process.stdout.write(JSON.stringify({{ checks, httpErrors }}));
        """,
    )
    assert res["httpErrors"] == []
    for k, passed in res["checks"].items():
        assert passed is True, f"Check {k!r} failed: got {passed!r}"


def test_reconcile_date_positions_apy_wizard_settings_and_409_wiring(
    live_gui_server: str, tmp_path: Path
):
    """
    Reconcile Date Positions, APY Validation, Welcome Wizard & Concurrency Wiring Verification:
      1. `P0-03`: Switching `#reconcile-date` in `#reconcile-dialog` updates `#reconcile-positions-tbody`
         to historical shares & basis held `<= effective_as_of` (instead of Today's holdings).
      2. `P1-02`: `#account-add-dialog` rejects `apy_percent > 100` or `< 0`, submits decimal `[0, 1]`,
         renders `4.25% APY` (never `425.00%`), and hydrates `4.25` on edit.
      3. `P1-32`: Welcome Wizard Step 2 (`#wizard-step2-form`) & finish (`#btn-finish-welcome-wizard`)
         synchronize `LOADED_PROFILE_VERSION` / `CURRENT_REVISION` so immediately editing Settings
         saves with `HTTP 200` (zero `HTTP 409`); `[data-delete-capex]` & bulk register actions
         thread `expected_version` / `expected_versions` and recover cleanly on `HTTP 409`.
    """
    today = eastern_today()
    d_early = (today - timedelta(days=30)).isoformat()
    d_hist = (today - timedelta(days=15)).isoformat()
    d_recent = (today - timedelta(days=2)).isoformat()
    today_iso = today.isoformat()
    cur_yr = today.year

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const {{ win, doc, httpErrors }} = await bootAppPage();
        const checks = {{}};
        const observedDeleteUrls = [];
        const observedBulkBodies = [];
        let injectCapexConflictOnce = false;
        let injectBulkConflictOnce = false;
        let capexIdForConflict = null;
        let bulkTxIdsForConflict = [];

        fetchHook = async (urlStr, opts) => {{
          if (typeof urlStr === "string" && urlStr.startsWith("/api/capex/") && opts?.method === "DELETE") {{
            observedDeleteUrls.push(urlStr);
            if (injectCapexConflictOnce && capexIdForConflict) {{
              injectCapexConflictOnce = false;
              const cxRow = (win.WC.state.payload?.widgets?.capex_register?.items || []).find(
                (it) => Number(it.id) === Number(capexIdForConflict)
              );
              await globalThis.fetch(BASE_URL + `/api/capex/${{capexIdForConflict}}`, {{
                method: "PATCH",
                headers: {{ "Content-Type": "application/json" }},
                body: JSON.stringify({{ notes: "Concurrent server bump", expected_version: cxRow?.version || 1 }}),
              }});
            }}
          }}
          if (typeof urlStr === "string" && urlStr === "/api/transactions/bulk-update" && opts?.method === "POST") {{
            const parsedBody = opts.body ? JSON.parse(opts.body) : {{}};
            observedBulkBodies.push(parsedBody);
            if (injectBulkConflictOnce && bulkTxIdsForConflict.length > 0) {{
              injectBulkConflictOnce = false;
              const targetId = bulkTxIdsForConflict[0];
              const targetVer = parsedBody?.expected_versions?.[String(targetId)] || 1;
              await globalThis.fetch(BASE_URL + `/api/transactions/${{targetId}}`, {{
                method: "PATCH",
                headers: {{ "Content-Type": "application/json" }},
                body: JSON.stringify({{ memo: "Concurrent bump", expected_version: targetVer }}),
              }});
            }}
          }}
        }};

        // -------------------------------------------------------------------
        // 1. P0-03: Historical `#reconcile-date` updates `#reconcile-positions-tbody`
        // -------------------------------------------------------------------
        const invAcct = await (await appFetch("/api/accounts", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ name: "Hist Reconcile IRA", account_type: "traditional", owner: "person_1" }}),
        }})).json();
        await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            account_id: invAcct.id,
            posted_date: {json.dumps(d_early)},
            tx_type: "buy",
            payee: "Early VTI",
            ticker: "VTI",
            shares_delta: 10,
            price_per_share: 200,
            amount: -2000,
          }}),
        }});
        await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            account_id: invAcct.id,
            posted_date: {json.dumps(d_recent)},
            tx_type: "buy",
            payee: "Recent VTI",
            ticker: "VTI",
            shares_delta: 5,
            price_per_share: 250,
            amount: -1250,
          }}),
        }});
        const taxAcct = await (await appFetch("/api/accounts", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ name: "Hist Reconcile Taxable", account_type: "taxable", owner: "person_1" }}),
        }})).json();
        await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            account_id: taxAcct.id,
            posted_date: {json.dumps(d_early)},
            tx_type: "buy",
            payee: "Early Taxable VTI",
            ticker: "VTI",
            shares_delta: 10,
            price_per_share: 200,
            amount: -2000,
          }}),
        }});
        await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            account_id: taxAcct.id,
            posted_date: {json.dumps(d_recent)},
            tx_type: "buy",
            payee: "Recent Taxable VTI",
            ticker: "VTI",
            shares_delta: 5,
            price_per_share: 250,
            amount: -1250,
          }}),
        }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await goTab(doc, "accounts");

        doc.querySelector('[data-widget-id="account_registers"] [data-open-dialog="reconcile-dialog"]').click();
        await doc.flush();
        const recAcctSel = doc.getElementById("reconcile-account");
        recAcctSel.value = String(invAcct.id);
        recAcctSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        const iraRowVti = doc
          .querySelectorAll("#reconcile-positions-tbody [data-reconcile-row]")
          .find((tr) => tr.querySelector('[data-reconcile-field="ticker"]')?.value === "VTI");
        const iraBasisHidden =
          Boolean(doc.getElementById("reconcile-basis-th")?.hidden) &&
          Boolean(iraRowVti?.querySelector("[data-reconcile-basis-cell]")?.hidden);

        recAcctSel.value = String(taxAcct.id);
        recAcctSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        const todayRowVti = doc
          .querySelectorAll("#reconcile-positions-tbody [data-reconcile-row]")
          .find((tr) => tr.querySelector('[data-reconcile-field="ticker"]')?.value === "VTI");
        checks.reconcileTodayShows15Shares =
          iraBasisHidden &&
          Boolean(todayRowVti) &&
          Number(todayRowVti.querySelector('[data-reconcile-field="target_shares"]')?.value) === 15 &&
          Number(todayRowVti.querySelector('[data-reconcile-field="cost_basis_total"]')?.value) === 2000 + 1250;

        const recDateInp = doc.getElementById("reconcile-date");
        recDateInp.value = {json.dumps(d_hist)};
        recDateInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        const histRowVti = doc
          .querySelectorAll("#reconcile-positions-tbody [data-reconcile-row]")
          .find((tr) => tr.querySelector('[data-reconcile-field="ticker"]')?.value === "VTI");
        checks.reconcileHistoricalDateShows10Shares =
          Boolean(histRowVti) &&
          Number(histRowVti.querySelector('[data-reconcile-field="target_shares"]')?.value) === 10 &&
          Number(histRowVti.querySelector('[data-reconcile-field="cost_basis_total"]')?.value) === 2000;
        doc.getElementById("reconcile-dialog").close();

        // -------------------------------------------------------------------
        // 2. P1-02: `apy_yield` validation, 4.25% display & edit hydration
        // -------------------------------------------------------------------
        doc.querySelector('[data-open-dialog="account-add-dialog"]').click();
        await doc.flush();
        const addAcctForm = doc.querySelector(".inline-add-account-form");
        addAcctForm.querySelector('input[name="name"]').value = "Batch 2B HYSA";
        addAcctForm.querySelector('select[name="account_type"]').value = "savings";
        doc.getElementById("acct-add-apy").value = "150";
        submitFormElement(addAcctForm);
        await doc.flush();
        const formErrTxt = addAcctForm.querySelector("[data-dialog-error]")?.textContent || "";
        checks.apyOver100RejectedClientSide = formErrTxt.includes("between 0 and 100");

        doc.getElementById("acct-add-apy").value = "-2";
        submitFormElement(addAcctForm);
        await doc.flush();
        checks.apyNegativeRejectedClientSide =
          (addAcctForm.querySelector("[data-dialog-error]")?.textContent || "").includes("between 0 and 100");

        doc.getElementById("acct-add-apy").value = "4.25";
        submitFormElement(addAcctForm);
        await doc.flush();

        const allAcctsAfterAdd = await (await appFetch("/api/accounts")).json();
        const hysa = allAcctsAfterAdd.find((a) => a.name === "Batch 2B HYSA");
        checks.apySavedAsDecimal = Boolean(hysa) && Math.abs(Number(hysa.apy_yield) - 0.0425) < 1e-6;
        const hysaRowText = doc.getElementById("register-accounts-tbody")?.textContent || "";
        checks.apyTableShows425Not42500 =
          hysaRowText.includes("4.25% APY") && !hysaRowText.includes("425.00% APY");

        doc.querySelector(`[data-edit-account="${{hysa.id}}"]`).click();
        await doc.flush();
        checks.apyEditHydratesPercent = Number(doc.getElementById("acct-add-apy").value) === 4.25;
        doc.getElementById("account-add-dialog").close();

        // -------------------------------------------------------------------
        // 4. P1-32: `[data-delete-capex]` expected_version & 409 recovery
        // -------------------------------------------------------------------
        const createdCx = await (await appFetch("/api/capex", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            name: "Concurrency HVAC",
            origin_type: "planned_future",
            cost: 12000,
            start_year: {cur_yr + 1},
          }}),
        }})).json();
        capexIdForConflict = createdCx.id;
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await goTab(doc, "projections");
        const delBtn = doc.querySelector(`[data-delete-capex="${{createdCx.id}}"]`);
        checks.capexDeleteButtonHasExpectedVersion =
          Boolean(delBtn) && Number(delBtn.getAttribute("data-expected-version")) === Number(createdCx.version);

        injectCapexConflictOnce = true;
        delBtn.click();
        await new Promise((r) => setTimeout(r, 15));
        const confirmDlg = doc.getElementById("confirm-delete-dialog");
        confirmDlg.returnValue = "delete";
        confirmDlg.close("delete");
        await doc.flush();
        const cxListAfter409 = await (await appFetch("/api/capex")).json();
        checks.capex409PreservedItemAndRefreshed =
          observedDeleteUrls.some((u) => u.includes(`expected_version=${{createdCx.version}}`)) &&
          cxListAfter409.some((it) => Number(it.id) === Number(createdCx.id));

        const refreshedDelBtn = doc.querySelector(`[data-delete-capex="${{createdCx.id}}"]`);
        refreshedDelBtn.click();
        await new Promise((r) => setTimeout(r, 15));
        confirmDlg.returnValue = "delete";
        confirmDlg.close("delete");
        await doc.flush();
        const cxListAfterRetry = await (await appFetch("/api/capex")).json();
        checks.capexDeleteRetrySucceeded = !cxListAfterRetry.some((it) => Number(it.id) === Number(createdCx.id));

        // -------------------------------------------------------------------
        // 5. P1-32: Bulk register action sends `expected_versions` & handles 409
        // -------------------------------------------------------------------
        const bulkAcct = await (await appFetch("/api/accounts", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ name: "Bulk 409 Checking", account_type: "checking", owner: "person_1" }}),
        }})).json();
        const b1 = await (await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            account_id: bulkAcct.id,
            posted_date: {json.dumps(today_iso)},
            tx_type: "cash_out",
            payee: "B2B Bulk 1",
            amount: -10,
            category: "essential",
          }}),
        }})).json();
        const b2 = await (await appFetch("/api/transactions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            account_id: bulkAcct.id,
            posted_date: {json.dumps(today_iso)},
            tx_type: "cash_out",
            payee: "B2B Bulk 2",
            amount: -20,
            category: "essential",
          }}),
        }})).json();
        bulkTxIdsForConflict = [b1.id, b2.id];
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await goTab(doc, "accounts");
        doc.getElementById("register-account-filter").value = String(bulkAcct.id);
        doc.getElementById("register-account-filter").dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        for (const tid of bulkTxIdsForConflict) {{
          const cb = doc.querySelector(`#register-tx-tbody input[data-select-tx-id="${{tid}}"]`);
          cb.checked = true;
          cb.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        }}
        await doc.flush();
        doc.getElementById("register-bulk-category-select").value = "dining";
        injectBulkConflictOnce = true;
        doc.getElementById("btn-register-bulk-categorize").click();
        await doc.flush();

        const bAfter409 = (await (await appFetch(`/api/transactions?account_id=${{bulkAcct.id}}`)).json()).transactions || [];
        checks.bulk409SentExpectedVersionsAndAborted =
          observedBulkBodies.length >= 1 &&
          Boolean(observedBulkBodies[0].expected_versions) &&
          Number(observedBulkBodies[0].expected_versions[String(b1.id)]) === Number(b1.version) &&
          bAfter409.every((t) => t.category === "essential");

        process.stdout.write(JSON.stringify({{ checks, httpErrors }}));
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    for k, passed in res["checks"].items():
        assert passed is True, f"Reconcile/APY/409 GUI check {k!r} failed: got {passed!r}"


def test_p1_31_html_js_python_bounds_parity_and_pruned_js(
    live_gui_server: str, tmp_path: Path
):
    """Automated HTML/JS <-> Python bounds parity gate + cross-field backend validation."""
    from pydantic import ValidationError

    from ebenezer.config import (
        CALC_MAX_CHANGE_CAP,
        CALC_MAX_INFLATION_RATE,
        CALC_MAX_MC_RUNS,
        CALC_MAX_SLIPPAGE_RATE_PCT,
        CALC_MAX_STOP_LOSS,
        CALC_MAX_SWR_ADJUSTMENT,
        CALC_MAX_TREND_WINDOW,
        CALC_MAX_WITHDRAWAL_FLOOR,
        CALC_MIN_CHANGE_CAP,
        CALC_MIN_INFLATION_RATE,
        CALC_MIN_MC_RUNS,
        CALC_MIN_SLIPPAGE_RATE_PCT,
        CALC_MIN_STOP_LOSS,
        CALC_MIN_SWR_ADJUSTMENT,
        CALC_MIN_TREND_WINDOW,
        CALC_MIN_WITHDRAWAL_FLOOR,
        PROFILE_MAX_CONTRIB_ANNUAL,
        PROFILE_MAX_HOUSEHOLD_SIZE,
        PROFILE_MAX_MMA_BAND_WEIGHT_PCT,
        PROFILE_MAX_MONETARY_ANNUAL,
        PROFILE_MAX_NAME_LENGTH,
        PROFILE_MAX_PENSION_END_AGE,
        PROFILE_MAX_PENSION_START_AGE,
        PROFILE_MAX_PLAN_END_AGE,
        PROFILE_MAX_RETIREMENT_AGE,
        PROFILE_MAX_SS_CLAIM_AGE,
        PROFILE_MAX_STATE_TAX_RATE_PCT,
        PROFILE_MAX_SWR_TARGET_PCT,
        PROFILE_MAX_TRACKED_TICKERS_LENGTH,
        PROFILE_MIN_HOUSEHOLD_SIZE,
        PROFILE_MIN_MMA_BAND_WEIGHT_PCT,
        PROFILE_MIN_PENSION_END_AGE,
        PROFILE_MIN_PENSION_START_AGE,
        PROFILE_MIN_PLAN_END_AGE,
        PROFILE_MIN_RETIREMENT_AGE,
        PROFILE_MIN_SS_CLAIM_AGE,
        PROFILE_MIN_STATE_TAX_RATE_PCT,
        PROFILE_MIN_SWR_TARGET_PCT,
        build_frontend_defaults_payload,
    )
    from ebenezer.database import init_database, update_user_profile
    from ebenezer.models import UserProfileUpdateRequest

    hydrated = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc } = await bootAppPage();
        const out = {};
        for (const el of doc.querySelectorAll("input[id], select[id], textarea[id]")) {
          const id = el.getAttribute("id");
          if (!id) continue;
          out[id] = {
            min: el.getAttribute("min"),
            max: el.getAttribute("max"),
            step: el.getAttribute("step"),
            minlength: el.getAttribute("minlength"),
            maxlength: el.getAttribute("maxlength"),
            data_bound: el.getAttribute("data-bound"),
          };
        }
        console.log(JSON.stringify({ els: out }));
        """,
    )
    els = hydrated["els"]
    for raw_id in (
        "prof-p1-name",
        "prof-ret-age",
        "prof-swr",
        "prof-inflation-rate",
        "prof-slippage-rate",
        "trend-ma-short",
        "trend-ma-stop",
        "acct-add-inherited-death-year",
        "acct-add-inherited-initial-divisor",
    ):
        assert els[raw_id]["data_bound"], f"Expected data-bound on #{raw_id}"

    min_inflation_pct = CALC_MIN_INFLATION_RATE * 100.0
    max_inflation_pct = CALC_MAX_INFLATION_RATE * 100.0
    defaults_bounds = build_frontend_defaults_payload()["bounds"]
    assert defaults_bounds["swr_target_pct"] == [PROFILE_MIN_SWR_TARGET_PCT, PROFILE_MAX_SWR_TARGET_PCT]
    assert defaults_bounds["slippage_rate_pct"] == [CALC_MIN_SLIPPAGE_RATE_PCT, CALC_MAX_SLIPPAGE_RATE_PCT]
    assert defaults_bounds["trend_window"] == [CALC_MIN_TREND_WINDOW, CALC_MAX_TREND_WINDOW]
    assert defaults_bounds["stop_loss"] == [CALC_MIN_STOP_LOSS, CALC_MAX_STOP_LOSS]
    assert defaults_bounds["mma_band_weight"] == [PROFILE_MIN_MMA_BAND_WEIGHT_PCT, PROFILE_MAX_MMA_BAND_WEIGHT_PCT]
    assert defaults_bounds["household_size"] == [PROFILE_MIN_HOUSEHOLD_SIZE, PROFILE_MAX_HOUSEHOLD_SIZE]
    assert defaults_bounds["state_tax_rate"] == [PROFILE_MIN_STATE_TAX_RATE_PCT, PROFILE_MAX_STATE_TAX_RATE_PCT]
    assert defaults_bounds["ss_claim_age"] == [PROFILE_MIN_SS_CLAIM_AGE, PROFILE_MAX_SS_CLAIM_AGE]
    assert defaults_bounds["pension_start_age"] == [PROFILE_MIN_PENSION_START_AGE, PROFILE_MAX_PENSION_START_AGE]
    assert defaults_bounds["pension_end_age"] == [PROFILE_MIN_PENSION_END_AGE, PROFILE_MAX_PENSION_END_AGE]
    assert defaults_bounds["retirement_age"] == [PROFILE_MIN_RETIREMENT_AGE, PROFILE_MAX_RETIREMENT_AGE]
    assert defaults_bounds["plan_end_age"] == [PROFILE_MIN_PLAN_END_AGE, PROFILE_MAX_PLAN_END_AGE]
    assert defaults_bounds["legacy_tax_rate_pct"] == [0.0, 100.0]
    assert defaults_bounds["inflation_rate_pct"] == [min_inflation_pct, max_inflation_pct]
    assert defaults_bounds["monetary_max"] == PROFILE_MAX_MONETARY_ANNUAL
    assert defaults_bounds["contrib_max"] == PROFILE_MAX_CONTRIB_ANNUAL
    assert defaults_bounds["name_max_len"] == PROFILE_MAX_NAME_LENGTH
    assert defaults_bounds["tracked_tickers_max_len"] == PROFILE_MAX_TRACKED_TICKERS_LENGTH

    # Verify HTML bounds match Python config & Pydantic schema
    numeric_checks = [
        ("prof-ret-age", PROFILE_MIN_RETIREMENT_AGE, PROFILE_MAX_RETIREMENT_AGE, "1"),
        ("prof-spouse-ret-age", PROFILE_MIN_RETIREMENT_AGE, PROFILE_MAX_RETIREMENT_AGE, "1"),
        ("prof-end-age", PROFILE_MIN_PLAN_END_AGE, PROFILE_MAX_PLAN_END_AGE, "1"),
        ("prof-spouse-end-age", PROFILE_MIN_PLAN_END_AGE, PROFILE_MAX_PLAN_END_AGE, "1"),
        ("prof-ss-age", PROFILE_MIN_SS_CLAIM_AGE, PROFILE_MAX_SS_CLAIM_AGE, "1"),
        ("prof-spouse-ss-age", PROFILE_MIN_SS_CLAIM_AGE, PROFILE_MAX_SS_CLAIM_AGE, "1"),
        ("prof-pension-start", PROFILE_MIN_PENSION_START_AGE, PROFILE_MAX_PENSION_START_AGE, "1"),
        ("prof-spouse-pension-start", PROFILE_MIN_PENSION_START_AGE, PROFILE_MAX_PENSION_START_AGE, "1"),
        ("prof-pension-end", PROFILE_MIN_PENSION_END_AGE, PROFILE_MAX_PENSION_END_AGE, "1"),
        ("prof-spouse-pension-end", PROFILE_MIN_PENSION_END_AGE, PROFILE_MAX_PENSION_END_AGE, "1"),
        ("prof-household-size", PROFILE_MIN_HOUSEHOLD_SIZE, PROFILE_MAX_HOUSEHOLD_SIZE, "1"),
        ("prof-state-tax", PROFILE_MIN_STATE_TAX_RATE_PCT, PROFILE_MAX_STATE_TAX_RATE_PCT, "any"),
        ("prof-swr", PROFILE_MIN_SWR_TARGET_PCT, PROFILE_MAX_SWR_TARGET_PCT, "any"),
        ("prof-legacy-tax", 0.0, 100.0, "any"),
        ("prof-inflation-rate", min_inflation_pct, max_inflation_pct, "0.1"),
        ("prof-swr-adjustment", CALC_MIN_SWR_ADJUSTMENT, CALC_MAX_SWR_ADJUSTMENT, "any"),
        ("prof-change-cap-upper", CALC_MIN_CHANGE_CAP, CALC_MAX_CHANGE_CAP, "any"),
        ("prof-change-cap-lower", CALC_MIN_CHANGE_CAP, CALC_MAX_CHANGE_CAP, "any"),
        ("prof-withdrawal-floor", CALC_MIN_WITHDRAWAL_FLOOR, CALC_MAX_WITHDRAWAL_FLOOR, "any"),
        ("prof-mc-runs", CALC_MIN_MC_RUNS, CALC_MAX_MC_RUNS, "1"),
        ("prof-slippage-rate", CALC_MIN_SLIPPAGE_RATE_PCT, CALC_MAX_SLIPPAGE_RATE_PCT, "0.01"),
        ("prof-planned-retirement-spend", 0, PROFILE_MAX_MONETARY_ANNUAL, "any"),
        ("prof-starting-net-pay", 0, PROFILE_MAX_MONETARY_ANNUAL, "any"),
        ("prof-starting-spending", 0, PROFILE_MAX_MONETARY_ANNUAL, "any"),
        ("prof-starting-trad-contrib", 0, PROFILE_MAX_CONTRIB_ANNUAL, "any"),
        ("prof-starting-roth-contrib", 0, PROFILE_MAX_CONTRIB_ANNUAL, "any"),
    ]
    for el_id, exp_min, exp_max, exp_step in numeric_checks:
        attrs = els[el_id]
        assert float(attrs["min"]) == pytest.approx(float(exp_min)), f"{el_id} min mismatch"
        assert float(attrs["max"]) == pytest.approx(float(exp_max)), f"{el_id} max mismatch"
        assert attrs.get("step") == exp_step, f"{el_id} step mismatch: {attrs.get('step')!r}"

    for win_id in (
        "trend-ma-short",
        "trend-ma-long",
        "trend-sma-short",
        "trend-sma-long",
        "trend-mma-rf-long",
        "trend-mma-b1-short",
        "trend-mma-b2-short",
        "trend-mma-b3-short",
    ):
        assert float(els[win_id]["min"]) == CALC_MIN_TREND_WINDOW
        assert float(els[win_id]["max"]) == CALC_MAX_TREND_WINDOW
        assert els[win_id].get("step") == "1"

    for stop_id in (
        "trend-ma-stop",
        "trend-sma-stop",
        "trend-mma-b1-stop",
        "trend-mma-b2-stop",
        "trend-mma-b3-stop",
    ):
        assert float(els[stop_id]["min"]) == pytest.approx(CALC_MIN_STOP_LOSS)
        assert float(els[stop_id]["max"]) == pytest.approx(CALC_MAX_STOP_LOSS)

    for wt_id in ("trend-mma-b1-weight", "trend-mma-b2-weight", "trend-mma-b3-weight"):
        assert float(els[wt_id]["min"]) == pytest.approx(PROFILE_MIN_MMA_BAND_WEIGHT_PCT)
        assert float(els[wt_id]["max"]) == pytest.approx(PROFILE_MAX_MMA_BAND_WEIGHT_PCT)

    assert els["prof-p1-name"].get("maxlength") == str(PROFILE_MAX_NAME_LENGTH)
    assert els["prof-p2-name"].get("maxlength") == str(PROFILE_MAX_NAME_LENGTH)
    assert els["prof-tracked-market-tickers"].get("maxlength") == str(PROFILE_MAX_TRACKED_TICKERS_LENGTH)
    assert els["new-category-name-input"].get("maxlength") == "80"
    assert els["dialog-new-category-name-input"].get("maxlength") == "80"
    assert els["settings-payee-rule-pattern"].get("maxlength") == "160"
    assert els["settings-payee-rule-norm"].get("maxlength") == "160"
    assert els["dialog-payee-rule-pattern"].get("maxlength") == "160"
    assert els["dialog-payee-rule-norm"].get("maxlength") == "160"
    assert els["acct-add-inherited-death-year"].get("min") == "1950"
    assert els["acct-add-inherited-death-year"].get("max") == "2150"
    assert els["acct-add-inherited-final-year"].get("min") == "1950"
    assert els["acct-add-inherited-final-year"].get("max") == "2150"
    assert float(els["acct-add-inherited-initial-divisor"]["min"]) == pytest.approx(1.0)
    assert float(els["acct-add-inherited-initial-divisor"]["max"]) == pytest.approx(120.0)

    # Verify Pydantic UserProfileUpdateRequest accepts swr_target_pct=0.5 and rejects cross-field violations
    assert UserProfileUpdateRequest(swr_target_pct=0.5).swr_target_pct == pytest.approx(0.5)
    curr_yr = eastern_today().year
    with pytest.raises(ValidationError):
        UserProfileUpdateRequest(birth_year=curr_yr - 60, plan_end_age=60)
    with pytest.raises(ValidationError):
        UserProfileUpdateRequest(pension_start_age=68, pension_end_age=65)
    with pytest.raises(ValidationError):
        UserProfileUpdateRequest(spouse_birth_year=curr_yr - 55, spouse_plan_end_age=55)
    with pytest.raises(ValidationError):
        UserProfileUpdateRequest(spouse_pension_start_age=70, spouse_pension_end_age=62)

    # Verify database.update_user_profile enforces bounds and merged-row cross-field checks
    db_p = tmp_path / "bounds_parity.db"
    init_database(db_path=db_p)
    update_user_profile({"birth_year": curr_yr - 50, "plan_end_age": 95, "swr_target_pct": 0.5}, db_path=db_p)
    with pytest.raises(ValueError, match="plan_end_age"):
        update_user_profile({"plan_end_age": 50}, db_path=db_p)
    with pytest.raises(ValueError, match="pension_end_age"):
        update_user_profile({"pension_start_age": 70, "pension_end_age": 65}, db_path=db_p)
    with pytest.raises(ValueError, match="swr_target_pct"):
        update_user_profile({"swr_target_pct": 0.4}, db_path=db_p)


def test_m3_p1_24_ui_p1_29_portfolios_and_p1_31_settings_validation(
    live_gui_server: str, tmp_path: Path
):
    """
    M3 regression oracles for:
    - P1-24 UI: `defensive_sweep_ticker` selector (`SHV`, `CASH`, custom `BND`, reject invalid/unseeded) & Portfolios badge + cache invalidation
    - P1-29: `onStateUpdated` timeframe reset, secondary portfolio `seedSleevesFromCurrentHoldings` isolation, zero/sub-$100 trace preservation, non-hardcoded `defensive_ticker: "CASH"`
    - P1-31: SWR `[0.5, 15.0]`, slippage `5.0`, trend `1000`, `legacy_tax_rate` explicit reject, cross-field horizon checks, `<details>` auto-open on `failField`, `#trend-override-category-select` revert on invalid edit
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        const checks = {};

        // 1. P1-31: Settings validation, <details> auto-open, legacy_tax_rate, cross-field horizons, trend select revert
        await goTab(doc, "settings");
        await doc.flush();

        // Collapse Advanced Settings & enter invalid slippage (5.1) -> failField must open <details> and focus
        const advDetails = doc.getElementById("settings-advanced-assumptions-panel");
        advDetails.open = false;
        const slipEl = doc.getElementById("prof-slippage-rate");
        slipEl.value = "5.1";
        submitFormElement(doc.getElementById("profile-form"));
        await doc.flush();
        checks.p131DetailsAutoOpened =
          advDetails.open === true &&
          doc.activeElement === slipEl &&
          slipEl.getAttribute("aria-invalid") === "true";

        // Restore valid slippage 5.0 (accepted!) & trend window 1000 (accepted!) & swr 0.5 (accepted!)
        slipEl.value = "5.0";
        const maLongEl = doc.getElementById("trend-ma-long");
        maLongEl.value = "1000";
        const swrEl = doc.getElementById("prof-swr");
        swrEl.value = "0.5";
        submitFormElement(doc.getElementById("profile-form"));
        await doc.flush();
        const profAfterBounds = await (await appFetch("/api/profile")).json();
        checks.p131UpperLowerBoundsAccepted =
          Math.abs(profAfterBounds.slippage_rate_pct - 5.0) < 1e-6 &&
          Math.abs(profAfterBounds.swr_target_pct - 0.5) < 1e-6 &&
          profAfterBounds.trend_strategy_overrides["stock-etfs"].STRATEGY_MA[0].ma_long === 1000;

        // legacy_tax_rate empty and >100 must explicitly fail (never silently clamp)
        const legEl = doc.getElementById("prof-legacy-tax");
        legEl.value = "";
        submitFormElement(doc.getElementById("profile-form"));
        await doc.flush();
        checks.p131LegacyEmptyRejected = legEl.getAttribute("aria-invalid") === "true";
        legEl.value = "120";
        submitFormElement(doc.getElementById("profile-form"));
        await doc.flush();
        checks.p131LegacyOver100Rejected = legEl.getAttribute("aria-invalid") === "true";
        legEl.value = "24";

        // Cross-field checks: plan_end_age <= age & pension_end_age < pension_start_age
        const currYr = Number(win.WC.fmt.todayIsoLocal().slice(0, 4));
        const byEl = doc.getElementById("prof-birth-year");
        const origBy = byEl.value;
        byEl.value = String(currYr - 60);
        const endAgeEl = doc.getElementById("prof-end-age");
        const origEndAge = endAgeEl.value;
        endAgeEl.value = "60";
        submitFormElement(doc.getElementById("profile-form"));
        await doc.flush();
        checks.p131CrossFieldPlanEndRejected = endAgeEl.getAttribute("aria-invalid") === "true";
        byEl.value = origBy;
        endAgeEl.value = origEndAge;

        const penEl = doc.getElementById("prof-pension");
        penEl.value = "10000";
        penEl.dispatchEvent(new MiniEvent("input"));
        const penStartEl = doc.getElementById("prof-pension-start");
        const penEndEl = doc.getElementById("prof-pension-end");
        penStartEl.value = "70";
        penEndEl.value = "65";
        submitFormElement(doc.getElementById("profile-form"));
        await doc.flush();
        checks.p131CrossFieldPensionEndRejected = penEndEl.getAttribute("aria-invalid") === "true";
        penEndEl.value = "95";
        penEl.value = "0";
        penEl.dispatchEvent(new MiniEvent("input"));

        // #trend-override-category-select invalid edit must revert select & preserve invalid input
        const trendCatSel = doc.getElementById("trend-override-category-select");
        trendCatSel.value = "stock-etfs";
        const maShortEl = doc.getElementById("trend-ma-short");
        maShortEl.value = "1001";
        trendCatSel.value = "bond-etfs";
        trendCatSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.p131TrendSelectRevertedOnInvalid =
          trendCatSel.value === "stock-etfs" &&
          maShortEl.value === "1001" &&
          maShortEl.getAttribute("aria-invalid") === "true";
        maShortEl.value = "50";
        maLongEl.value = "200";
        swrEl.value = "4.0";
        slipEl.value = "0.05";

        // 2. P1-24 UI: Select SHV, CASH, custom BND, and reject invalid/unseeded custom ticker
        const sweepSel = doc.getElementById("prof-defensive-sweep-select");
        const sweepCustom = doc.getElementById("prof-defensive-sweep-custom");
        const sweepCustomWrap = doc.getElementById("prof-defensive-sweep-custom-wrap");
        checks.p124DefaultSweepIsBil = sweepSel.value === "BIL" && sweepCustomWrap.hidden === true;

        sweepSel.value = "SHV";
        sweepSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const profShv = await (await appFetch("/api/profile")).json();
        checks.p124SelectShvPersisted = profShv.defensive_sweep_ticker === "SHV";

        sweepSel.value = "CASH";
        sweepSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const profCash = await (await appFetch("/api/profile")).json();
        checks.p124SelectCashPersisted = profCash.defensive_sweep_ticker === "CASH";

        sweepSel.value = "__custom__";
        sweepSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        checks.p124CustomWrapShown = sweepCustomWrap.hidden === false;

        // Invalid custom ticker (MD_123) rejected by JS
        sweepCustom.value = "MD_123";
        submitFormElement(doc.getElementById("profile-form"));
        await doc.flush();
        checks.p124RejectsMdCustom = sweepCustom.getAttribute("aria-invalid") === "true";

        // Valid bundled custom ticker (BND) persists
        sweepCustom.value = "BND";
        sweepCustom.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        const profBnd = await (await appFetch("/api/profile")).json();
        checks.p124CustomBndPersisted = profBnd.defensive_sweep_ticker === "BND";

        // 3. Leave Settings -> Portfolios: check badge, backtest invalidation, timeframe reset, sleeve payloads, seed isolation
        await goTab(doc, "portfolios");
        await doc.flush();
        const sweepBadgeText = doc.getElementById("portfolio-active-sweep-badge")?.textContent || "";
        checks.p124PortfoliosDisplaysSweepBadge = sweepBadgeText.includes("BND");

        // Switch timeframe to 3Y (populates BACKTEST_WINDOW_DATA with defensive_sweep_ticker=BND)
        doc.querySelector('[data-portfolio-range="3y"]').click();
        await doc.flush();
        const threeYrActiveBefore = doc.querySelector('[data-portfolio-range="3y"]')?.classList.contains("is-active");

        // Go back to Settings, switch sweep to SHY, return to Portfolios -> BACKTEST_WINDOW_DATA invalidated & 3Y reset to Max
        await goTab(doc, "settings");
        await doc.flush();
        doc.getElementById("prof-defensive-sweep-select").value = "SHY";
        doc.getElementById("prof-defensive-sweep-select").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        await goTab(doc, "portfolios");
        await doc.flush();
        const maxActiveAfter = doc.querySelector('[data-portfolio-range="max"]')?.classList.contains("is-active");
        const sweepBadgeShy = doc.getElementById("portfolio-active-sweep-badge")?.textContent || "";
        checks.p129BacktestInvalidatedAndTimeframeReset =
          Boolean(threeYrActiveBefore) && Boolean(maxActiveAfter) && sweepBadgeShy.includes("SHY");

        // P1-29: Verify normal strategy save omits hardcoded "CASH", while explicit non-"CASH" override is preserved
        const putPayloads = [];
        fetchHook = async (url, opts) => {
          if (String(url).includes("/strategy") && opts?.method === "PUT") {
            putPayloads.push(JSON.parse(opts.body));
          }
        };
        const stratSel = doc.getElementById("strategy-selector-select");
        stratSel.value = "preset:trend_60_40_mma";
        stratSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("btn-save-portfolio-strategy").click();
        await doc.flush();
        fetchHook = null;
        checks.p129NoHardcodedCashOnSave =
          putPayloads.length === 1 &&
          putPayloads[0].sleeves.every((s) => s.defensive_ticker === undefined);

        // Verify explicit non-"CASH" sleeve override preserved across state sync & re-save
        const pidActive = doc.getElementById("portfolio-active-select").value;
        await appFetch(`/api/portfolios/${encodeURIComponent(pidActive)}/strategy`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sleeves: [{ ticker: "SPY", target_weight_pct: 100, trend_rule: "MA", defensive_ticker: "TFLO" }],
          }),
        });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        const putPayloads2 = [];
        fetchHook = async (url, opts) => {
          if (String(url).includes("/strategy") && opts?.method === "PUT") {
            putPayloads2.push(JSON.parse(opts.body));
          }
        };
        doc.getElementById("btn-save-portfolio-strategy").click();
        await doc.flush();
        fetchHook = null;
        checks.p129ExplicitSleeveDefensivePreserved =
          putPayloads2.length === 1 && putPayloads2[0].sleeves[0].defensive_ticker === "TFLO";

        // P1-29: Secondary empty portfolio must NOT seed from primary/household nwBuckets
        const secPort = await (await appFetch("/api/portfolios", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Empty Secondary Portfolio" }),
        })).json();
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await goTab(doc, "portfolios");
        await doc.flush();
        doc.getElementById("portfolio-active-select").value = secPort.id;
        doc.getElementById("portfolio-active-select").dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        doc.getElementById("btn-seed-strategy-holdings").click();
        await doc.flush();
        const seedErrText = doc.getElementById("strategy-inline-error")?.textContent || "";
        checks.p129SecondarySeedIsolated =
          seedErrText.includes("No open ticker holdings found");

        // P1-29: Linear scale preserves exact 0 and <100 values without Math.max(100, ...) clamping
        const secPort0 = win.WC.state.payload.portfolios_data[secPort.id].portfolios[0];
        secPort0.sampled_dates = ["2024-01-01", "2024-01-02", "2024-01-03"];
        secPort0.growth_of_10000 = [0, 50, 250];
        secPort0.drawdown_curve = [0, 0, 0];
        secPort0.exposure_curve = [100, 100, 100];
        doc.querySelector('[data-portfolio-scale="linear"]').click();
        await doc.flush();
        const linCall = doc.getElementById("portfolio-equity-chart")?.__plotlyCall;
        checks.p129LinearPreservesZeroAndSub100 =
          Boolean(linCall) &&
          linCall.traces[0].y[0] === 0 &&
          linCall.traces[0].y[1] === 50 &&
          linCall.traces[0].y[2] === 250;

        doc.querySelector('[data-portfolio-scale="log"]').click();
        await doc.flush();
        const logCall = doc.getElementById("portfolio-equity-chart")?.__plotlyCall;
        checks.p129LogGuardsZeroOnly =
          Boolean(logCall) &&
          logCall.traces[0].y[0] === 100 &&
          logCall.traces[0].y[1] === 50 &&
          logCall.traces[0].y[2] === 250;

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    for k, passed in res["checks"].items():
        assert passed is True, f"M3 P1-24/29/31 check {k!r} failed: got {passed!r}"


def test_busy_progress_polling_and_sole_datafile_delete_welcome_wizard_reset(
    live_gui_server: str, tmp_path: Path
):
    """
    End-to-end GUI verification for:
      1. `#global-busy-banner` `500 ms` `GET /api/progress` polling (`#global-busy-text`,
         `#global-busy-pct`, determinate `<progress value="...">` vs. indeterminate omitted
         `value`, and immediate timer teardown when `BUSY_DEPTH === 0`).
      2. Deleting the sole remaining datafile (`files.length === 1`) for both `'my_household'`
         and `'demo_household'`, verifying tailored confirmation copy, reset to a fresh empty
         `'My Household'` file, and automatic re-opening of `#welcome-wizard-dialog` at Step 1.
    """
    from ebenezer.progress_tracker import progress_scope

    det_dir = tmp_path / "det_prog"
    ind_dir = tmp_path / "ind_prog"
    sole_dir = tmp_path / "sole_delete"
    det_dir.mkdir(parents=True, exist_ok=True)
    ind_dir.mkdir(parents=True, exist_ok=True)
    sole_dir.mkdir(parents=True, exist_ok=True)

    # 1a. Determinate live progress over real HTTP against live_gui_server
    with progress_scope(
        "csv_import",
        "Importing transactions (225 of 500 rows)…",
        current=225,
        total=500,
    ):
        det_res = _run_node_gui_scenario(
            det_dir,
            live_gui_server,
            r"""
            const { doc, win, httpErrors } = await bootAppPage();
            win.setInterval = globalThis.setInterval;
            win.clearInterval = globalThis.clearInterval;
            let progressHits = 0;
            fetchHook = async (url) => {
              if (String(url).includes("/api/progress")) {
                progressHits += 1;
              }
            };
            const checks = {};
            await win.WC.ui.withGlobalBusy("Uploading statement…", async () => {
              checks.initialBannerVisible = doc.getElementById("global-busy-banner").hidden === false;
              checks.initialIndeterminate = !doc.getElementById("global-busy-progress").hasAttribute("value");
              await new Promise((r) => setTimeout(r, 650));
              checks.polledAtLeastOnce = progressHits >= 1;
              checks.updatedBusyText =
                doc.getElementById("global-busy-text").textContent ===
                "Importing transactions (225 of 500 rows)…";
              checks.updatedBusyPct =
                doc.getElementById("global-busy-pct").hidden === false &&
                doc.getElementById("global-busy-pct").textContent === "45%";
              checks.determinateProgressValue =
                doc.getElementById("global-busy-progress").getAttribute("value") === "45";
            });
            const hitsAtEnd = progressHits;
            checks.bannerHiddenWhenIdle = doc.getElementById("global-busy-banner").hidden === true;
            checks.progressResetWhenIdle =
              !doc.getElementById("global-busy-progress").hasAttribute("value") &&
              doc.getElementById("global-busy-pct").hidden === true;
            await new Promise((r) => setTimeout(r, 650));
            checks.pollingStoppedImmediatelyWhenIdle = progressHits === hitsAtEnd;
            fetchHook = null;
            process.stdout.write(JSON.stringify({ checks, httpErrors }));
            """,
        )
    assert det_res["httpErrors"] == [], f"Unexpected HTTP errors: {det_res['httpErrors']}"
    for k, passed in det_res["checks"].items():
        assert passed is True, f"Determinate progress check {k!r} failed: got {passed!r}"

    # 1b. Indeterminate stage progress over real HTTP
    with progress_scope(
        "dashboard_tax",
        "Solving multi-year tax & withdrawal projections…",
    ):
        ind_res = _run_node_gui_scenario(
            ind_dir,
            live_gui_server,
            r"""
            const { doc, win, httpErrors } = await bootAppPage();
            const checks = {};
            await win.WC.ui.withGlobalBusy("Refreshing…", async () => {
              await win.WC.ui.pollBusyProgressOnce();
              checks.indeterminateStageText =
                doc.getElementById("global-busy-text").textContent ===
                "Solving multi-year tax & withdrawal projections…";
              checks.indeterminateOmitsValue =
                !doc.getElementById("global-busy-progress").hasAttribute("value") &&
                doc.getElementById("global-busy-pct").hidden === true;
            });
            process.stdout.write(JSON.stringify({ checks, httpErrors }));
            """,
        )
    assert ind_res["httpErrors"] == [], f"Unexpected HTTP errors: {ind_res['httpErrors']}"
    for k, passed in ind_res["checks"].items():
        assert passed is True, f"Indeterminate progress check {k!r} failed: got {passed!r}"

    # 2. Sole datafile deletion (both non-default `demo_household` and `my_household`)
    sole_res = _run_node_gui_scenario(
        sole_dir,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage();
        const checks = {};

        // Ensure we start from a clean 1-file state by loading demo and removing any extra files
        await win.WC.api.request("/api/datafiles/load-demo", { method: "POST", body: JSON.stringify({}) });
        const dfInit = await win.WC.api.request("/api/datafiles", { method: "GET" });
        for (const f of dfInit.files) {
          if (f.slug !== "demo_household") {
            await win.WC.api.request(`/api/datafiles/${encodeURIComponent(f.slug)}`, { method: "DELETE" });
          }
        }
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        if (doc.getElementById("welcome-wizard-dialog").open) {
          doc.getElementById("welcome-wizard-dialog").close();
        }

        await goTab(doc, "settings");
        await doc.flush();

        const delBtn = doc.getElementById("btn-datafile-delete");
        checks.soleDeleteButtonEnabled =
          win.WC.state.payload.datafiles.files.length === 1 &&
          win.WC.state.payload.datafiles.active_slug === "demo_household" &&
          delBtn.disabled === false;

        // Click Delete… on sole remaining file -> check tailored message & cancel first
        delBtn.click();
        await new Promise((r) => setTimeout(r, 15));
        const confirmDlg = doc.getElementById("confirm-delete-dialog");
        const confirmMsg = doc.getElementById("confirm-delete-message").textContent;
        const confirmLabel = doc.getElementById("btn-confirm-delete-entity").textContent;
        checks.soleDeleteTailoredCopy =
          confirmDlg.open === true &&
          confirmMsg.includes("only data file") &&
          confirmMsg.includes("My Household") &&
          confirmMsg.includes("Welcome Wizard") &&
          confirmLabel === "Delete & reset";

        confirmDlg.close("cancel");
        await doc.flush();
        checks.cancelPreservesSoleDemoFile =
          win.WC.state.payload.datafiles.active_slug === "demo_household" &&
          win.WC.state.payload.widgets.account_registers.accounts.length >= 1 &&
          doc.getElementById("welcome-wizard-dialog").open === false;

        // Confirm Delete & reset on sole `demo_household` -> resets to empty `my_household` & opens Welcome Wizard!
        delBtn.click();
        await new Promise((r) => setTimeout(r, 15));
        doc.getElementById("btn-confirm-delete-entity").click();
        await doc.flush();

        checks.soleDemoDeletedAndResetToMyHousehold =
          win.WC.state.payload.datafiles.active_slug === "my_household" &&
          win.WC.state.payload.datafiles.files.length === 1 &&
          win.WC.state.payload.widgets.account_registers.accounts.length === 0 &&
          win.WC.state.payload.user_profile.profile_configured === false &&
          win.WC.state.payload.user_profile.onboarding_completed === false;
        checks.welcomeWizardOpenedOnReset =
          doc.getElementById("welcome-wizard-dialog").open === true &&
          doc.getElementById("wizard-step-1").hidden === false;

        // Close wizard, add an account & configure `my_household`, then delete sole `my_household` in place!
        doc.getElementById("welcome-wizard-dialog").close();
        await appFetch("/api/accounts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Temporary Checking", account_type: "checking", owner: "person_1" }),
        });
        await appFetch("/api/profile", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ person_1_name: "Jordan", onboarding_completed: true }),
        });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await goTab(doc, "settings");
        await doc.flush();
        checks.myHouseholdSeededBeforeInPlaceReset =
          win.WC.state.payload.widgets.account_registers.accounts.length === 1 &&
          doc.getElementById("btn-datafile-delete").disabled === false;

        doc.getElementById("btn-datafile-delete").click();
        await new Promise((r) => setTimeout(r, 15));
        doc.getElementById("btn-confirm-delete-entity").click();
        await doc.flush();

        checks.soleMyHouseholdInPlaceReset =
          win.WC.state.payload.datafiles.active_slug === "my_household" &&
          win.WC.state.payload.widgets.account_registers.accounts.length === 0 &&
          win.WC.state.payload.user_profile.person_1_name === "Person 1" &&
          win.WC.state.payload.user_profile.onboarding_completed === false &&
          doc.getElementById("welcome-wizard-dialog").open === true;

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert sole_res["httpErrors"] == [], f"Unexpected HTTP errors: {sole_res['httpErrors']}"
    for k, passed in sole_res["checks"].items():
        assert passed is True, f"Sole datafile delete check {k!r} failed: got {passed!r}"


def test_settings_hints_popovers_category_flush_comboboxes_and_sample_picker_oracles(
    live_gui_server: str,
    tmp_db_path: Path,
    tmp_path: Path,
):
    """
    GUI & Python oracle verification for Settings, Categories & Sample Picker:
      1. Factual non-prescriptive `#prof-state-tax-hint` (`IL`/`PA` vs `CO`) and mixed-age
         `#prof-aca-premium-hint` (`B-Set-1`).
      2. `#tax-healthcare-popover` & `#starting-estimates-popover`, MMA `%` trailing-stop hints,
         and `"Saved · Projections update when you leave Settings"` status badge.
      3. Dirty category row auto-flush on tab exit (`B-Set-2`, without clicking row `Save` or `focusout`).
      4. Single-box `role="combobox"` on `#settings-payee-rule-category-filter`,
         `#dialog-payee-rule-category-filter`, and `#category-delete-reassign-filter`.
      5. `#sample-picker-dialog` `"Switch to loaded file →"` preserving sandbox edits vs
         `"Reset to defaults"` (`B-Mod-6`).
    """
    from ebenezer.database import list_category_rules

    now_yr = eastern_today().year

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        f"""
        const {{ doc, win, httpErrors }} = await bootAppPage("#settings");
        const checks = {{}};

        // 1a. Factual non-prescriptive #prof-state-tax-hint on IL / PA vs CO
        const stateSel = doc.getElementById("prof-state");
        const stateHint = doc.getElementById("prof-state-tax-hint");
        stateSel.value = "IL";
        stateSel.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        const ilVisible = stateHint.hidden === false;
        const ilText = stateHint.textContent || "";

        stateSel.value = "PA";
        stateSel.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        const paVisible = stateHint.hidden === false;

        stateSel.value = "CO";
        stateSel.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        const coHidden = stateHint.hidden === true;

        checks.stateTaxHintFactualAndNonPrescriptive =
          ilVisible &&
          paVisible &&
          coHidden &&
          ilText.includes("Exempts IRA, 401(k), pension, and Social Security") &&
          ilText.includes("taxing regular wages, taxable brokerage interest, and capital gains") &&
          !/set your|you should|enter 0/i.test(ilText);

        // 1b. Mixed-age #prof-aca-premium-hint (Person 1 age 66 on Medicare + Person 2 age 61 pre-65)
        const partnerCb = doc.getElementById("prof-has-partner");
        if (!partnerCb.checked) {{
          partnerCb.checked = true;
          partnerCb.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        }}
        doc.getElementById("prof-p2-name").value = "Sam";
        doc.getElementById("prof-birth-year").value = "{now_yr - 66}";
        doc.getElementById("prof-birth-year").dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        doc.getElementById("prof-spouse-birth-year").value = "{now_yr - 61}";
        doc.getElementById("prof-spouse-birth-year").dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        doc.getElementById("prof-household-size").value = "2";
        doc.getElementById("prof-household-size").dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const acaWrap = doc.getElementById("prof-aca-premium-wrap");
        const acaInp = doc.getElementById("prof-aca-premium");
        acaInp.value = "24000";
        acaInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const acaHintText = doc.getElementById("prof-aca-premium-hint")?.textContent || "";
        checks.mixedAgeAcaPremiumHintAccurate =
          acaWrap.hidden === false &&
          acaHintText.includes("$12,000/person") &&
          acaHintText.includes("household size 2 − seniors on Medicare, now 1") &&
          acaHintText.includes("400% FPL uses full household size 2");

        // Commit valid profile edit while remaining on Settings -> verify deferred recalculation badge text
        acaInp.dispatchEvent(new MiniEvent("change", {{ bubbles: true }}));
        await doc.flush();
        const saveBadgeText = doc.getElementById("profile-save-status")?.textContent || "";
        checks.savedDeferredBadgeOnSettings =
          saveBadgeText === "Saved · Projections update when you leave Settings";

        // 2. #tax-healthcare-popover, #starting-estimates-popover & MMA % trailing-stop hints
        const thBtn = doc.getElementById("btn-tax-healthcare-info");
        const thPop = doc.getElementById("tax-healthcare-popover");
        thBtn.click();
        const thOpen = Boolean(thPop && thPop.hasAttribute("data-popover-open"));
        thBtn.click();
        const thClosed = Boolean(thPop && !thPop.hasAttribute("data-popover-open"));

        doc.querySelector("#starting-estimates-accordion summary").click();
        await doc.flush();
        const seBtn = doc.getElementById("btn-starting-estimates-info");
        const sePop = doc.getElementById("starting-estimates-popover");
        seBtn.click();
        const seOpen = Boolean(sePop && sePop.hasAttribute("data-popover-open"));
        seBtn.click();
        const seClosed = Boolean(sePop && !sePop.hasAttribute("data-popover-open"));

        const advDetails = doc.getElementById("settings-advanced-assumptions-panel");
        advDetails.open = true;
        const b1StopInp = doc.getElementById("trend-mma-b1-stop");
        const b1StopHint = doc.getElementById("trend-mma-b1-stop-hint");
        const b2StopHint = doc.getElementById("trend-mma-b2-stop-hint");
        const b3StopHint = doc.getElementById("trend-mma-b3-stop-hint");
        const defaultHintsOk =
          (b1StopHint?.textContent || "").includes("% trailing stop from peak") &&
          (b2StopHint?.textContent || "").includes("% trailing stop from peak") &&
          (b3StopHint?.textContent || "").includes("% trailing stop from peak");
        b1StopInp.value = "0.82";
        b1StopInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const liveUpdatedB1Hint = b1StopHint?.textContent === "18.0% trailing stop from peak";
        b1StopInp.value = "0.87";
        b1StopInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        checks.settingsPopoversAndMmaStopHintsWired =
          thOpen && thClosed && seOpen && seClosed && defaultHintsOk && liveUpdatedB1Hint;

        // 3. Single-box role="combobox" on #settings-payee-rule-category-filter, #dialog-payee-rule-category-filter & #category-delete-reassign-filter
        await win.WC.ui.openAppDialog("category-rules-dialog");
        await doc.flush();
        const checkSingleCombobox = (inputId, selectId) => {{
          const inp = doc.getElementById(inputId);
          const sel = doc.getElementById(selectId);
          return (
            Boolean(inp && sel) &&
            inp.getAttribute("role") === "combobox" &&
            inp.getAttribute("data-single-cat-combobox") === "true" &&
            sel.classList.contains("sr-only") === true
          );
        }};
        checks.allThreeSettingsAndModalCategoryComboboxesSingleBox =
          checkSingleCombobox("settings-payee-rule-category-filter", "settings-payee-rule-category") &&
          checkSingleCombobox("dialog-payee-rule-category-filter", "dialog-payee-rule-category") &&
          checkSingleCombobox("category-delete-reassign-filter", "category-delete-reassign-select");
        doc.getElementById("category-rules-dialog").close();
        await doc.flush();

        // 4. Dirty category row auto-flush on tab exit (B-Set-2: type Annual Max without clicking Save or focusout, then switch tab)
        const targetCatRow =
          doc.querySelector('tr[data-settings-cat-row="groceries"]') ||
          doc.querySelector("tr[data-settings-cat-row]");
        const testedCatKey = targetCatRow.getAttribute("data-settings-cat-row");
        const capMaxInp = targetCatRow.querySelector("[data-settings-cat-max]");
        capMaxInp.value = "9850";
        capMaxInp.dispatchEvent(new MiniEvent("input", {{ bubbles: true }}));
        const wasDirtyBeforeLeave =
          win.WC.ui.hasDirtySettingsCategoryRows() === true &&
          win.WC.getTab("settings").needsExitFlush() === true;

        await goTab(doc, "overview");
        await doc.flush();
        checks.dirtyCategoryRowAutoFlushedOnTabExit =
          wasDirtyBeforeLeave &&
          win.WC.ui.hasDirtySettingsCategoryRows() === false;

        // 5. #sample-picker-dialog: "Switch to loaded file →" preserves sandbox edits vs "Reset to defaults" (B-Mod-6)
        await goTab(doc, "settings");
        doc.getElementById("btn-load-demo-data").click();
        await doc.flush();
        const openStarterBtn = doc.querySelector('[data-select-sample="starter_debt_paydown"]');
        const initialOpenAction = openStarterBtn?.getAttribute("data-sample-action") === "open";
        openStarterBtn.click();
        await doc.flush();

        const loadedStarterSlug = win.WC.state.payload.datafiles.active_slug;
        // Make a sandbox edit inside the loaded sample datafile
        await appFetch("/api/profile", {{
          method: "PATCH",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ person_1_name: "Sandbox Edited Starter" }}),
        }});

        // Switch back to my_household
        await appFetch("/api/datafiles/switch", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ slug: "my_household" }}),
        }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await goTab(doc, "settings");
        await doc.flush();

        // Open #sample-picker-dialog -> starter_debt_paydown shows "Switch to loaded file →" + "Reset to defaults"
        doc.getElementById("btn-load-demo-data").click();
        await doc.flush();
        const switchBtn = doc.querySelector('[data-select-sample="starter_debt_paydown"]');
        const resetBtn = doc.querySelector('[data-reset-sample="starter_debt_paydown"]');
        const renderedSwitchAndReset =
          Boolean(switchBtn && resetBtn) &&
          switchBtn.getAttribute("data-sample-action") === "switch" &&
          (switchBtn.textContent || "").includes("Switch to loaded file") &&
          (resetBtn.textContent || "").includes("Reset to defaults");

        // Click "Switch to loaded file →" -> sandbox edit MUST remain intact!
        switchBtn.click();
        await doc.flush();
        const preservedSandboxEdit =
          win.WC.state.payload.datafiles.active_slug === loadedStarterSlug &&
          win.WC.state.payload.user_profile.person_1_name === "Sandbox Edited Starter";

        // Switch back to my_household, open #sample-picker-dialog, and click "Reset to defaults"
        await appFetch("/api/datafiles/switch", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ slug: "my_household" }}),
        }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await goTab(doc, "settings");
        await doc.flush();
        doc.getElementById("btn-load-demo-data").click();
        await doc.flush();
        doc.querySelector('[data-reset-sample="starter_debt_paydown"]').click();
        await doc.flush();
        const resetRestoredDefaultName =
          win.WC.state.payload.datafiles.active_slug === loadedStarterSlug &&
          win.WC.state.payload.user_profile.person_1_name !== "Sandbox Edited Starter";

        // Restore active file back to my_household so Python tmp_db_path assertion inspects my_household
        await appFetch("/api/datafiles/switch", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ slug: "my_household" }}),
        }});
        await win.WC.api.refreshDashboard({{ resetDirtyForms: true }});
        await doc.flush();

        checks.samplePickerSwitchPreservesSandboxVsResetReloads =
          initialOpenAction &&
          renderedSwitchAndReset &&
          preservedSandboxEdit &&
          resetRestoredDefaultName;

        process.stdout.write(JSON.stringify({{ checks, testedCatKey, httpErrors }}));
        """,
    )
    assert res["httpErrors"] == [], f"Unexpected HTTP errors: {res['httpErrors']}"
    for k, passed in res["checks"].items():
        assert passed is True, f"Settings oracle check {k!r} failed: got {passed!r}"

    persisted_rules = {
        str(r["category_key"]).strip().lower(): r for r in list_category_rules(db_path=tmp_db_path)
    }
    tested_key = str(res["testedCatKey"]).strip().lower()
    assert tested_key in persisted_rules
    assert float(persisted_rules[tested_key]["annual_max_dollars"]) == pytest.approx(9850.0, abs=0.01)


def test_v080_round2_sql_vs_js_differential_and_gui_lifecycles(
    live_gui_server: str, tmp_path: Path
) -> None:
    """
    Round 2 GUI & SQL-vs-JS Differential Parity Suite (`A4`, `A10`, `A11`, `A12.1..3`, `P3 #6, #7`):
      - `EB_LOWER` Unicode (`café`/`CAFÉ`), split `transfer_account_id` exact-category (`transfer`/`rmd`/`taxes`),
        and multi-word cross-column search parity between `filterTransactionsClientSide` and `GET /api/transactions`
      - Inline `payee` edit + delayed PATCH + immediate sort-header click serialization (`PATCH` completes before `GET`)
      - Inline `category` combobox typing + outside click onto sort header commits category
      - Overview Top Payees custom-period drilldown carries `start_date` and `end_date`
      - `$0` split row populates `[data-dialog-error]` immediately and clears when fixed
      - Settings collapsed-accordion invalid blur re-opens `<details>` and blocks tab exit until valid
      - `total_count > transactions.length` truncation bar + server sort fetch
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#accounts");

        const chk = await win.WC.api.request("/api/accounts", {
          method: "POST",
          body: JSON.stringify({ name: "Operating Checking", account_type: "checking" }),
        });
        const ira = await win.WC.api.request("/api/accounts", {
          method: "POST",
          body: JSON.stringify({ name: "Trad IRA", account_type: "traditional" }),
        });

        await win.WC.api.request("/api/transactions", {
          method: "POST",
          body: JSON.stringify({
            account_id: chk.id,
            posted_date: "2026-03-01",
            payee: "CAFÉ DE FLORE",
            amount: -24.50,
            tx_type: "cash_out",
            category: "dining",
            memo: "Espresso morning",
          }),
        });
        await win.WC.api.request("/api/transactions", {
          method: "POST",
          body: JSON.stringify({
            account_id: chk.id,
            posted_date: "2026-03-02",
            payee: "café boulud",
            amount: -65.00,
            tx_type: "cash_out",
            category: "dining",
            memo: "Lunch",
          }),
        });
        await win.WC.api.request("/api/transactions", {
          method: "POST",
          body: JSON.stringify({
            account_id: chk.id,
            posted_date: "2026-03-03",
            payee: "Whole Foods Market",
            amount: -120.00,
            tx_type: "cash_out",
            category: "groceries",
            memo: "Weekly produce",
          }),
        });
        await win.WC.api.request("/api/transactions", {
          method: "POST",
          body: JSON.stringify({
            account_id: ira.id,
            posted_date: "2026-03-04",
            payee: "IRA RMD Split Distribution",
            amount: -5000.00,
            tx_type: "cash_out",
            category: "split",
            splits: [
              { amount: -4000.00, category: "rmd", transfer_account_id: chk.id, memo: "Net RMD to checking" },
              { amount: -1000.00, category: "taxes", memo: "Federal withholding" },
            ],
          }),
        });
        const t1 = await win.WC.api.request("/api/transactions", {
          method: "POST",
          body: JSON.stringify({
            account_id: chk.id,
            posted_date: "2026-03-10",
            payee: "Zeta Vendor",
            amount: -55.00,
            tx_type: "cash_out",
            category: "essential",
          }),
        });

        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();

        const allRes = await win.WC.api.request("/api/transactions?limit=500&include_closed=true&include_superseded=true&sort_by=date&sort_dir=desc");
        const allTxs = allRes.transactions;
        const allAccts = win.WC.state.payload.widgets.account_registers.accounts;
        const S = win.WC.accounts.state;

        async function compareCase({ search = "", exactCat = "", sortBy = "date", sortDir = "desc" }) {
          S.SELECTED_REGISTER_ACCOUNT_ID = "all";
          S.SHOW_CLOSED_ACCOUNTS = true;
          S.SHOW_SUPERSEDED_ENTRIES = true;
          S.REGISTER_START_DATE = "";
          S.REGISTER_END_DATE = "";
          S.REGISTER_SEARCH_QUERY = search;
          S.SELECTED_EXACT_CATEGORY_KEY = exactCat;
          S.SELECTED_REGISTER_CATEGORY = exactCat ? `exact:${exactCat}` : "all";
          S.REGISTER_SORT_BY = sortBy;
          S.REGISTER_SORT_DIR = sortDir;

          const jsIds = win.WC.accounts
            .sortTransactionsClientSide(
              win.WC.accounts.filterTransactionsClientSide(allTxs, allAccts, win.WC.state.payload)
            )
            .map((t) => t.id);

          const qs = new URLSearchParams({
            limit: "500",
            include_closed: "true",
            include_superseded: "true",
            sort_by: sortBy,
            sort_dir: sortDir,
          });
          if (search) qs.set("search", search);
          if (exactCat) qs.set("category", exactCat);
          const sqlRes = await win.WC.api.request(`/api/transactions?${qs.toString()}`);
          const sqlIds = sqlRes.transactions.map((t) => t.id);
          return { jsIds, sqlIds };
        }

        const parity = {
          unicodeLower: await compareCase({ search: "café", sortBy: "payee", sortDir: "asc" }),
          unicodeUpper: await compareCase({ search: "CAFÉ", sortBy: "payee", sortDir: "desc" }),
          multiWordCrossCol: await compareCase({ search: "whole groceries" }),
          multiWordAcct: await compareCase({ search: "withholding ira" }),
          splitExactTransfer: await compareCase({ exactCat: "transfer" }),
          splitExactRmd: await compareCase({ exactCat: "rmd" }),
          splitExactTaxes: await compareCase({ exactCat: "taxes" }),
        };

        // Reset filter state and render Accounts register
        S.REGISTER_RANGE = "all";
        S.REGISTER_START_DATE = "";
        S.REGISTER_END_DATE = "";
        S.REGISTER_SEARCH_QUERY = "";
        S.SELECTED_EXACT_CATEGORY_KEY = "";
        S.SELECTED_REGISTER_CATEGORY = "all";
        S.REGISTER_SORT_BY = "date";
        S.REGISTER_SORT_DIR = "desc";
        await goTab(doc, "overview");
        await goTab(doc, "accounts");
        doc.querySelector(`[data-select-register-account="${chk.id}"]`).click();
        await doc.flush();

        // 1. `A4`: Inline payee edit + delayed PATCH + immediate sort-header click
        const callOrder = [];
        const origReq = win.WC.api.request;
        win.WC.api.request = async (url, opts = {}) => {
          const method = String(opts.method || "GET").toUpperCase();
          if (String(url).includes("?inline=1") && method === "PATCH") {
            callOrder.push("PATCH_START");
            await new Promise((r) => setTimeout(r, 40));
            const out = await origReq(url, opts);
            callOrder.push("PATCH_DONE");
            return out;
          }
          if (String(url).startsWith("/api/transactions?")) {
            callOrder.push("GET_START");
          }
          return origReq(url, opts);
        };

        const payeeCell = doc.querySelector(`[data-inline-cell="payee"][data-tx-id="${t1.id}"]`);
        payeeCell.click();
        await doc.flush();
        const payeeInp = payeeCell.querySelector(".register-inline-editor");
        payeeInp.value = "Alpha Renamed Vendor";
        doc.querySelector('[data-sort-register="payee"]').click();
        await new Promise((r) => setTimeout(r, 90));
        await doc.flush();

        // 2. `A12.1`: Inline category combobox typing + outside click onto sort header commits category
        const catCell = doc.querySelector(`[data-inline-cell="category"][data-tx-id="${t1.id}"]`);
        catCell.click();
        await doc.flush();
        const catFilterInp = catCell.querySelector("[data-inline-cat-filter]");
        catFilterInp.value = "dining";
        catFilterInp.dispatchEvent(win.WC.ui.createSyntheticDomEvent("input", { bubbles: true }));
        await doc.flush();
        const sortCatBtn = doc.querySelector('[data-sort-register="category"]');
        sortCatBtn.dispatchEvent(win.WC.ui.createSyntheticDomEvent("mousedown", { bubbles: true }));
        sortCatBtn.click();
        await new Promise((r) => setTimeout(r, 90));
        await doc.flush();
        win.WC.api.request = origReq;

        const verifyTxs = await win.WC.api.request(`/api/transactions?account_id=${chk.id}&limit=20`);
        const updatedT1 = verifyTxs.transactions.find((x) => x.id === t1.id);

        // 3. `A12.2`: Overview Top Payees custom period drilldown carries start_date & end_date
        await goTab(doc, "overview");
        await doc.flush();
        const sStart = doc.getElementById("sankey-start-date");
        const sEnd = doc.getElementById("sankey-end-date");
        sStart.value = "2026-03-01";
        sEnd.value = "2026-03-15";
        sStart.dispatchEvent(win.WC.ui.createSyntheticDomEvent("change", { bubbles: true }));
        await new Promise((r) => setTimeout(r, 40));
        await doc.flush();
        const topPayeeBtn = doc.querySelector("#overview-top-payees-tbody [data-drill-payee]");
        const drilledPayee = topPayeeBtn ? topPayeeBtn.getAttribute("data-drill-payee") : "";
        if (topPayeeBtn) topPayeeBtn.click();
        await new Promise((r) => setTimeout(r, 40));
        await doc.flush();
        const drillState = {
          activeTab: win.WC.state.activeTab,
          searchVal: doc.getElementById("register-search-input")?.value || "",
          startDate: win.WC.accounts.state.REGISTER_START_DATE,
          endDate: win.WC.accounts.state.REGISTER_END_DATE,
          range: win.WC.accounts.state.REGISTER_RANGE,
        };

        // 4. `P3 #7`: Split dialog $0 row populates `[data-dialog-error]` immediately and clears when fixed
        await goTab(doc, "accounts");
        await doc.flush();
        doc.getElementById("btn-add-register-entry").click();
        await doc.flush();
        const splitToggle = doc.getElementById("tx-is-split-toggle");
        splitToggle.checked = true;
        splitToggle.dispatchEvent(win.WC.ui.createSyntheticDomEvent("change", { bubbles: true }));
        await doc.flush();
        const parentAmt = doc.getElementById("tx-add-amount");
        parentAmt.value = "-50";
        parentAmt.dispatchEvent(win.WC.ui.createSyntheticDomEvent("input", { bubbles: true }));
        const splitAmts = doc.querySelectorAll('input[data-split-field="amount"]');
        splitAmts[0].value = "-50";
        splitAmts[0].dispatchEvent(win.WC.ui.createSyntheticDomEvent("input", { bubbles: true }));
        splitAmts[1].value = "0";
        splitAmts[1].dispatchEvent(win.WC.ui.createSyntheticDomEvent("input", { bubbles: true }));
        await doc.flush();
        const txErrEl = doc.querySelector("#transaction-add-dialog [data-dialog-error]");
        const splitZeroErrText = txErrEl && !txErrEl.hidden ? txErrEl.textContent : "";
        splitAmts[0].value = "-30";
        splitAmts[0].dispatchEvent(win.WC.ui.createSyntheticDomEvent("input", { bubbles: true }));
        splitAmts[1].value = "-20";
        splitAmts[1].dispatchEvent(win.WC.ui.createSyntheticDomEvent("input", { bubbles: true }));
        await doc.flush();
        const splitErrCleared = Boolean(!txErrEl || txErrEl.hidden || !txErrEl.textContent);
        doc.getElementById("transaction-add-dialog").close();

        // 5. `P3 #6`: Truncation bar + server sort fetch when `total_count > transactions.length`
        S.REGISTER_RANGE = "all";
        S.REGISTER_START_DATE = "";
        S.REGISTER_END_DATE = "";
        S.REGISTER_SEARCH_QUERY = "";
        S.REGISTER_ROW_LIMIT = 3;
        await win.WC.accounts.fetchFilteredRegisterTransactions();
        win.WC.accounts.updateRegisterTableDomOnly();
        await doc.flush();
        const truncBar = doc.getElementById("register-truncated-hint");
        const truncShown = Boolean(truncBar && !truncBar.hidden);
        let serverSortCalls = 0;
        win.WC.api.request = async (url, opts) => {
          if (String(url).startsWith("/api/transactions?") && String(url).includes("sort_by=amount")) {
            serverSortCalls += 1;
          }
          return origReq(url, opts);
        };
        doc.querySelector('[data-sort-register="amount"]').click();
        await new Promise((r) => setTimeout(r, 40));
        await doc.flush();
        win.WC.api.request = origReq;

        // 6. `A12.3`: Settings collapsed-accordion invalid blur re-assertion + tab-exit block
        await goTab(doc, "settings");
        await doc.flush();
        const advDetails = doc.getElementById("settings-advanced-assumptions-panel");
        advDetails.open = true;
        const mcInp = doc.getElementById("prof-mc-runs");
        mcInp.value = "5";
        mcInp.dispatchEvent(win.WC.ui.createSyntheticDomEvent("input", { bubbles: true }));
        advDetails.open = false;
        mcInp.dispatchEvent(win.WC.ui.createSyntheticDomEvent("focusout", { bubbles: true }));
        await new Promise((r) => setTimeout(r, 30));
        await doc.flush();
        const detailsReopened = Boolean(advDetails.open);

        const tabSwitchRes = await win.WC.selectAppTab("overview");
        await doc.flush();
        const blockedState = {
          tabSwitchRes,
          activeTab: win.WC.state.activeTab,
          preservedInvalidVal: mcInp.value,
          statusBanner: doc.getElementById("profile-save-status")?.textContent || "",
        };

        mcInp.value = "250";
        mcInp.dispatchEvent(win.WC.ui.createSyntheticDomEvent("change", { bubbles: true }));
        await new Promise((r) => setTimeout(r, 30));
        await win.WC.selectAppTab("overview");
        await doc.flush();
        const unblockedTab = win.WC.state.activeTab;

        process.stdout.write(JSON.stringify({
          parity,
          callOrder,
          updatedPayee: updatedT1?.payee,
          updatedCategory: updatedT1?.category,
          drilledPayee,
          drillState,
          splitZeroErrText,
          splitErrCleared,
          truncShown,
          serverSortCalls,
          detailsReopened,
          blockedState,
          unblockedTab,
          httpErrors,
        }));
        """,
    )
    assert res["httpErrors"] == []
    assert len(res["parity"]["unicodeLower"]["sqlIds"]) == 2
    for p_key, p_pair in res["parity"].items():
        assert p_pair["jsIds"] == p_pair["sqlIds"], f"SQL-vs-JS mismatch on {p_key}: {p_pair}"

    patch_done_idx = res["callOrder"].index("PATCH_DONE")
    get_indices_after = [i for i, tag in enumerate(res["callOrder"]) if tag == "GET_START"]
    assert all(i > patch_done_idx for i in get_indices_after), f"Race order: {res['callOrder']}"
    assert res["updatedPayee"] == "Alpha Renamed Vendor"
    assert res["updatedCategory"] == "dining"

    assert res["drilledPayee"] != ""
    assert res["drillState"]["activeTab"] == "accounts"
    assert res["drillState"]["searchVal"] == res["drilledPayee"]
    assert res["drillState"]["startDate"] == "2026-03-01"
    assert res["drillState"]["endDate"] == "2026-03-15"
    assert res["drillState"]["range"] == "custom"

    assert "non-zero" in res["splitZeroErrText"].lower()
    assert res["splitErrCleared"] is True
    assert res["truncShown"] is True
    assert res["serverSortCalls"] >= 1

    assert res["detailsReopened"] is True
    assert res["blockedState"]["tabSwitchRes"] is False
    assert res["blockedState"]["activeTab"] == "settings"
    assert res["blockedState"]["preservedInvalidVal"] == "5"
    assert "highlighted" in res["blockedState"]["statusBanner"].lower()
    assert res["unblockedTab"] == "overview"


def test_settings_relocation_schedule_a_and_asset_location_constant_controls_and_jargon(
    live_gui_server: str, tmp_path: Path
) -> None:
    """Exercises Constant Settings Controls (Move year disabled when Future state blank; Schedule A overrides disabled with live register dollar hints when Pull from register active), starting Schedule A inputs, asset location, SALT cap toggle, popover copy, and jargon guard."""
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        """
        const { doc, win, httpErrors } = await bootAppPage("#settings");
        const checks = {};
        const futSt = doc.getElementById("prof-future-state");
        const futYr = doc.getElementById("prof-future-state-year");
        const futYrWrap = doc.getElementById("prof-future-state-year-wrap");
        const futYrHint = doc.getElementById("prof-future-state-year-hint");
        const locTax = doc.getElementById("prof-local-tax");
        const saMode = doc.getElementById("prof-itemized-deduction-mode");
        const saInfoBtn = doc.getElementById("btn-schedule-a-info");
        const saPop = doc.getElementById("schedule-a-popover");
        const ovrPt = doc.getElementById("prof-override-property-tax");
        const ovrMi = doc.getElementById("prof-override-mortgage-interest");
        const ovrCh = doc.getElementById("prof-override-charitable");
        const ovrMd = doc.getElementById("prof-override-medical");
        const stPt = doc.getElementById("prof-starting-property-tax");
        const stMi = doc.getElementById("prof-starting-mortgage-interest");
        const stCh = doc.getElementById("prof-starting-charitable");
        const stMd = doc.getElementById("prof-starting-medical");
        const assetLoc = doc.getElementById("prof-asset-location-mode");
        const extSalt = doc.getElementById("prof-extend-salt-cap");

        // 1. Default state: Future state blank -> Move year disabled in place; Schedule A Pull from register -> overrides disabled with live $ hints
        checks.moveYearDisabledWhenFutureStateBlank =
          futSt.value === "" && futYr.disabled === true && futYrWrap.classList.contains("is-mode-inactive") &&
          (futYrHint.textContent || "").includes("Inactive");
        checks.overridesDisabledInRegisterModeWithDollarHints =
          saMode.value === "from_register" &&
          ovrPt.disabled === true && ovrMi.disabled === true && ovrCh.disabled === true && ovrMd.disabled === true &&
          (doc.getElementById("prof-override-property-tax-hint")?.textContent || "").includes("$") &&
          (doc.getElementById("prof-override-mortgage-interest-hint")?.textContent || "").includes("$");

        // 2. Popover & plain-language jargon guard across all new Settings copy
        saInfoBtn.click();
        const combinedCopy = [
          saPop?.textContent || "",
          doc.getElementById("prof-itemized-deduction-mode-hint")?.textContent || "",
          doc.getElementById("prof-asset-location-mode-hint")?.textContent || "",
        ].join(" ").toLowerCase();
        checks.noBannedJargonInNewSettingsCopy = !/(telemetry|lumpy|statutory|decumulation|waterfall|capex|simple moving average)/.test(combinedCopy);

        // 3. Enable Future state -> Move year enables and persists alongside local tax, asset location, SALT cap, and custom overrides
        const chEv = () => win.WC.ui.createSyntheticDomEvent("change", { bubbles: true });
        locTax.value = "3.88"; locTax.dispatchEvent(chEv());
        futSt.value = "FL"; futSt.dispatchEvent(chEv());
        checks.moveYearEnabledWhenFutureStateSelected = futYr.disabled === false && !futYrWrap.classList.contains("is-mode-inactive");
        futYr.value = "2033"; futYr.dispatchEvent(chEv());
        saMode.value = "custom_override"; saMode.dispatchEvent(chEv());
        checks.overridesEnabledInCustomMode = ovrPt.disabled === false && ovrMi.disabled === false && ovrCh.disabled === false && ovrMd.disabled === false;
        ovrPt.value = "12500"; ovrPt.dispatchEvent(chEv());
        ovrMi.value = "18000"; ovrMi.dispatchEvent(chEv());
        ovrCh.value = "5500"; ovrCh.dispatchEvent(chEv());
        ovrMd.value = "2200"; ovrMd.dispatchEvent(chEv());
        stPt.value = "6000"; stPt.dispatchEvent(chEv());
        stMi.value = "14000"; stMi.dispatchEvent(chEv());
        stCh.value = "2500"; stCh.dispatchEvent(chEv());
        stMd.value = "1200"; stMd.dispatchEvent(chEv());
        assetLoc.value = "uniform"; assetLoc.dispatchEvent(chEv());
        extSalt.checked = true; extSalt.dispatchEvent(chEv());
        await new Promise((r) => setTimeout(r, 60));
        await doc.flush();

        const profSaved = await win.WC.api.request("/api/profile");
        checks.persistedAllStep4ProfileFields =
          Math.abs(Number(profSaved.local_tax_rate) - 3.88) < 0.001 &&
          profSaved.future_state === "FL" && Number(profSaved.future_state_year) === 2033 &&
          profSaved.itemized_deduction_mode === "custom_override" &&
          Number(profSaved.override_property_tax_annual) === 12500 &&
          Number(profSaved.override_mortgage_interest_annual) === 18000 &&
          Number(profSaved.override_charitable_annual) === 5500 &&
          Number(profSaved.override_medical_annual) === 2200 &&
          Number(profSaved.starting_property_tax_annual) === 6000 &&
          Number(profSaved.starting_mortgage_interest_annual) === 14000 &&
          Number(profSaved.starting_charitable_annual) === 2500 &&
          Number(profSaved.starting_medical_annual) === 1200 &&
          profSaved.asset_location_mode === "uniform" &&
          profSaved.extend_salt_cap === true;

        // 4. Clearing Future state disables Move year again cleanly
        futSt.value = ""; futSt.dispatchEvent(chEv());
        await new Promise((r) => setTimeout(r, 40));
        checks.moveYearDisabledAgainWhenCleared = futYr.disabled === true;

        process.stdout.write(JSON.stringify({ checks, httpErrors }));
        """,
    )
    assert res["httpErrors"] == []
    for k, ok in res["checks"].items():
        assert ok is True, f"Step 4 Settings GUI check {k!r} failed: {res['checks']}"


def test_settings_mcp_connect_generator_loopback_non_local_and_static_demo(
    live_gui_server: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies Milestone M2 (`Connect AI Assistant (Local Read-Only MCP)`):
      1. `get_mcp_setup_info` and `GET /api/network-access` return full MCP setup metadata on
         loopback and `None` on non-local (`EBENEZER_TRUST_PROXY_HEADERS=1`) requests.
      2. Settings accordion renders all 4 clients × 3 launch modes × `--mcp-redact-details` toggle
         on loopback, copies snippets cleanly, and hides on non-loopback and static demo sessions.
    """
    from fastapi.testclient import TestClient
    from ebenezer.main import app
    from ebenezer.network_access import AUTH_SESSION_COOKIE_NAME, issue_session_cookie_token
    from ebenezer.server_control import get_mcp_setup_info

    assert get_mcp_setup_info(is_local_request=False) is None
    local_info = get_mcp_setup_info(is_local_request=True)
    assert local_info is not None
    assert local_info["server_name"] == "ebenezer-money"
    assert local_info["docker_container_name"] == "ebenezer"
    assert local_info["docker_volume"] == "ebenezer_data:/data"
    assert local_info["docker_image"] == "ghcr.io/ebenezermoneyllc/ebenezer:latest"
    assert local_info["default_redact_details"] is True
    assert set(local_info["launch_modes"].keys()) == {
        "local_venv",
        "docker_exec",
        "docker_run_standalone",
    }

    client = TestClient(app)
    local_ctrl = client.get("/api/network-access").json()["server_control"]
    assert local_ctrl["is_local_request"] is True
    assert local_ctrl["mcp_setup"]["server_name"] == "ebenezer-money"

    monkeypatch.setenv("EBENEZER_TRUST_PROXY_HEADERS", "1")
    token = issue_session_cookie_token()
    remote_ctrl = client.get(
        "/api/network-access",
        headers={"Cookie": f"{AUTH_SESSION_COOKIE_NAME}={token}"},
    ).json()["server_control"]
    assert remote_ctrl["is_local_request"] is False
    assert remote_ctrl["mcp_setup"] is None
    monkeypatch.delenv("EBENEZER_TRUST_PROXY_HEADERS", raising=False)

    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, nav, httpErrors } = await bootAppPage("#settings");
        await doc.flush();

        const acc = doc.getElementById("settings-mcp-connect-accordion");
        const clientSel = doc.getElementById("mcp-connect-client-select");
        const launchSel = doc.getElementById("mcp-connect-launch-select");
        const redactChk = doc.getElementById("mcp-connect-redact-checkbox");
        const codeEl = doc.getElementById("mcp-connect-snippet-code");
        const copyBtn = doc.getElementById("btn-mcp-connect-copy");
        const badgeEl = doc.getElementById("mcp-connect-mode-badge");
        const chEv = () => win.WC.ui.createSyntheticDomEvent("change", { bubbles: true });

        const visibleOnLoopback = acc.hidden === false;
        const defaultRedactChecked = redactChk.checked === true;
        const matrix = {};
        for (const clientKey of ["claude_desktop", "claude_code", "cursor_windsurf", "generic_mcp"]) {
          clientSel.value = clientKey;
          clientSel.dispatchEvent(chEv());
          for (const launchMode of ["local_venv", "docker_exec", "docker_run_standalone"]) {
            launchSel.value = launchMode;
            launchSel.dispatchEvent(chEv());
            for (const redact of [true, false]) {
              redactChk.checked = redact;
              redactChk.dispatchEvent(chEv());
              await doc.flush();
              matrix[`${clientKey}:${launchMode}:${redact}`] = {
                snippet: codeEl.textContent,
                badge: badgeEl.textContent,
              };
            }
          }
        }

        redactChk.checked = true;
        redactChk.dispatchEvent(chEv());
        clientSel.value = "claude_desktop";
        clientSel.dispatchEvent(chEv());
        launchSel.value = "local_venv";
        launchSel.dispatchEvent(chEv());
        await doc.flush();
        copyBtn.click();
        await doc.flush();
        const copiedSnippet = nav.clipboard.copiedText;
        const copyBtnLabelAfterClick = copyBtn.textContent;

        win.WC.ui.renderSettingsMcpConnect({
          server_control: { is_local_request: false, mcp_setup: null },
        });
        const hiddenWhenNonLocal = acc.hidden === true;

        const origStaticDemo = win.WC.isStaticDemo;
        win.WC.isStaticDemo = () => true;
        win.WC.ui.renderSettingsMcpConnect({
          server_control: { is_local_request: true, mcp_setup: { server_name: "ebenezer-money" } },
        });
        const hiddenInStaticDemo = acc.hidden === true;
        win.WC.isStaticDemo = origStaticDemo;

        process.stdout.write(JSON.stringify({
          httpErrors,
          visibleOnLoopback,
          defaultRedactChecked,
          matrix,
          copiedSnippet,
          copyBtnLabelAfterClick,
          hiddenWhenNonLocal,
          hiddenInStaticDemo,
        }));
        """,
    )
    assert res["httpErrors"] == []
    assert res["visibleOnLoopback"] is True
    assert res["defaultRedactChecked"] is True
    assert res["hiddenWhenNonLocal"] is True
    assert res["hiddenInStaticDemo"] is True
    assert res["copyBtnLabelAfterClick"] == "Copied"
    assert '"ebenezer-money"' in res["copiedSnippet"]

    for client_key in ("claude_desktop", "claude_code", "cursor_windsurf", "generic_mcp"):
        for launch_mode in ("local_venv", "docker_exec", "docker_run_standalone"):
            for redact in (True, False):
                entry = res["matrix"][f"{client_key}:{launch_mode}:{str(redact).lower()}"]
                snippet = entry["snippet"]
                assert ("Masked PII" in entry["badge"]) is redact
                if client_key == "claude_code":
                    assert snippet.startswith("claude mcp add --transport stdio --scope user ebenezer-money -- ")
                    assert ("--mcp-redact-details" in snippet) is redact
                    if launch_mode == "docker_exec":
                        assert "docker exec -i ebenezer python -m ebenezer --mcp" in snippet
                    elif launch_mode == "docker_run_standalone":
                        assert "docker run -i --rm -v ebenezer_data:/data" in snippet
                    else:
                        assert "--mcp" in snippet
                else:
                    parsed = json.loads(snippet)
                    srv = parsed["mcpServers"]["ebenezer-money"]
                    args = srv["args"]
                    assert ("--mcp-redact-details" in args) is redact
                    if launch_mode == "docker_exec":
                        assert srv["command"] == "docker"
                        assert args[:3] == ["exec", "-i", "ebenezer"]
                    elif launch_mode == "docker_run_standalone":
                        assert srv["command"] == "docker"
                        assert args[:4] == ["run", "-i", "--rm", "-v"]
                        assert "ebenezer_data:/data" in args
                    else:
                        assert srv["command"] == local_info["python_command"]
                        assert "--mcp" in args





