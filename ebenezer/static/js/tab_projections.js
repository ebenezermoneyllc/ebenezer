/**
 * Ebenezer Money Projections Tab Coordinator (`tab_projections.js`)
 *
 * Thin coordinator wiring the `projections/*` modules (`WC.projections`) into
 * `WC.registerTab("projections", ...)`.
 *
 * Zero raw hex or hardcoded rgba literals; zero client-side financial compounding.
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC || !WC.projections) {
    throw new Error("eb_core.js and projections/* modules must load before tab_projections.js");
  }

  const P = WC.projections;
  const S = P.state;
  const {
    withGlobalBusy,
    confirmDestructiveAction,
    openAppDialog,
    showNotice,
    runUiAsync,
    initPopovers,
  } = WC.ui;

  function rerenderProjectionsTab() {
    const grid = document.getElementById("dashboard-grid");
    const state = P.getEffectiveProjectionsPayload(WC.state.payload);
    if (!grid || !state || WC.state.activeTab !== "projections") return;
    P.renderGrid(grid, state);
    initPopovers(grid);
    P.mountCharts(state);
  }

  async function executeWhatIfRequest(reqPayload) {
    try {
      await withGlobalBusy("Evaluating What-If scenario…", async () => {
        const res = await WC.api.request("/api/projections/what-if", {
          method: "POST",
          body: JSON.stringify(reqPayload),
        });
        WC.state.whatIfResult = res;
        WC.state.whatIfSourceRevision = Number(
          WC.state.payload?.system_state?.state_revision || WC.state.revision || 1
        );
        S.WHAT_IF_DRAWER_OPEN = true;
        rerenderProjectionsTab();
      });
      return true;
    } catch (err) {
      const msg = (err && (err.userMessage || err.message)) || String(err);
      const errAfter = document.getElementById("what-if-error");
      if (errAfter) {
        errAfter.textContent = msg;
        errAfter.hidden = false;
      } else {
        showNotice(msg, true);
      }
      return false;
    }
  }

  async function patchProfileField(updates, busyLabel) {
    const profileVer = WC.state.payload?.user_profile?.version;
    const body = { ...updates };
    if (profileVer) {
      body.expected_version = Number(profileVer);
    }
    await withGlobalBusy(busyLabel, async () => {
      try {
        const updated = await WC.api.request("/api/profile", {
          method: "PATCH",
          body: JSON.stringify(body),
        });
        if (updated && typeof WC.api.syncProfileState === "function") {
          await WC.api.syncProfileState(updated, { refreshRevision: false });
        }
        await WC.api.refreshDashboard();
      } catch (err) {
        if (err && err.status === 409) {
          await WC.api.refreshDashboard({ resetDirtyForms: false });
        }
        throw err;
      }
    });
  }

  function init() {
    P.bindCapexDialogHandlers();

    if (S.LISTENERS_BOUND) return;
    S.LISTENERS_BOUND = true;

    const grid = document.getElementById("dashboard-grid");
    if (!grid) return;

    grid.addEventListener(
      "toggle",
      (e) => {
        if (WC.state.activeTab !== "projections") return;
        if (e.target && e.target.id === "capex-accordion") {
          S.CAPEX_ACCORDION_OPEN = Boolean(e.target.open);
        } else if (e.target && e.target.id === "beneficiary-rmd-accordion") {
          S.BENEFICIARY_ACCORDION_OPEN = Boolean(e.target.open);
        } else {
          P.handleSsSweepToggle?.(e);
        }
      },
      true
    );

    grid.addEventListener("input", (e) => {
      if (WC.state.activeTab !== "projections" || !e.target) return;
      if (e.target.closest("#what-if-drawer")) {
        P.markWhatIfFieldDirtyByElement?.(e.target);
        P.syncWhatIfDraftFromDom(P.getEffectiveProjectionsPayload(WC.state.payload));
        const errEl = document.getElementById("what-if-error");
        if (errEl) {
          errEl.hidden = true;
          errEl.textContent = "";
        }
      }
    });

    grid.addEventListener(
      "change",
      runUiAsync(async (e) => {
        if (WC.state.activeTab !== "projections" || !e.target) return;
        const action = e.target.getAttribute("data-action");
        if (!action) return;
        const ssChange = P.handleSsSweepChange?.(e);
        if (ssChange) { await ssChange; return; }

        if (action === "change-retirement-basis") {
          P.cancelActiveSsSweepStream?.({ silent: true });
          const saved = P.getSavedProfileDefaults(WC.state.payload);
          const nextVal = String(e.target.value || "auto");
          S.PROJ_OVERRIDES.retirement_return_basis =
            nextVal === saved.retirement_return_basis ? null : nextVal;
          await P.applyProjectionsBackendOverride(
            "Testing retirement return basis…"
          );
        } else if (action === "change-optimization-goal") {
          P.cancelActiveSsSweepStream?.({ silent: true });
          P.resetSsSweepUiState?.();
          const saved = P.getSavedProfileDefaults(WC.state.payload);
          const nextGoal = String(e.target.value || "heirs");
          S.PROJ_OVERRIDES.optimization_goal =
            nextGoal === saved.optimization_goal ? null : nextGoal;
          await P.applyProjectionsBackendOverride(
            "Testing tax modeling objective…"
          );
        } else if (action === "change-haircut") {
          P.cancelActiveSsSweepStream?.({ silent: true });
          const saved = P.getSavedProfileDefaults(WC.state.payload);
          const nextHc = String(e.target.value || "0%");
          S.PROJ_OVERRIDES.return_haircut = nextHc === saved.return_haircut ? null : nextHc;
          await P.applyProjectionsBackendOverride(
            "Testing return stress scenario…"
          );
        } else if (action === "toggle-stage3-sepp") {
          await patchProfileField(
            { enable_sepp: Boolean(e.target.checked) },
            "Updating Rule 72(t) preference…"
          );
        } else if (action === "change-sorr-shock") {
          S.SORR_SHOCK_ID = e.target.value || "none";
          rerenderProjectionsTab();
        } else if (action === "change-stage3-sepp-rate") {
          S.STAGE3_SEPP_RATE = e.target.value || "5pct";
          rerenderProjectionsTab();
        } else if (action === "change-stage3-sepp-table") {
          S.STAGE3_SEPP_TABLE = e.target.value || "single_life";
          rerenderProjectionsTab();
        } else if (action === "change-whatif-planning-mode") {
          P.markWhatIfFieldDirtyByElement?.(e.target);
          const draft = P.syncWhatIfDraftFromDom(
            P.getEffectiveProjectionsPayload(WC.state.payload)
          );
          const nextMode = String(e.target.value || draft.retirement_planning_mode || "fixed_both");
          draft.retirement_planning_mode = nextMode;
          rerenderProjectionsTab();
          const modeEl = document.getElementById("whatif-planning-mode");
          if (modeEl && typeof modeEl.focus === "function") {
            modeEl.focus();
          }
        } else if (action === "change-beneficiary-schedule-account") {
          S.SELECTED_BENEFICIARY_ACCOUNT_ID = e.target.value || "all";
          S.BENEFICIARY_ACCORDION_OPEN = true;
          rerenderProjectionsTab();
        }
      })
    );

    grid.addEventListener(
      "click",
      runUiAsync(async (e) => {
        if (WC.state.activeTab !== "projections" || WC.state.busyDepth > 0) return;
        const ssClick = P.handleSsSweepClick?.(e);
        if (ssClick) { await ssClick; return; }

        if (e.target.closest("#btn-unconfigured-goto-settings")) {
          WC.ui.focusInlineProfileSettings();
          return;
        }

        const editAcctBtn = e.target.closest("[data-edit-account]");
        if (editAcctBtn && typeof WC.accounts?.openEditAccountDialog === "function") {
          const acctId = Number(editAcctBtn.getAttribute("data-edit-account"));
          let accounts = WC.state.payload?.widgets?.account_registers?.accounts || [];
          let acct = accounts.find((a) => Number(a.id) === acctId);
          if (!acct) {
            accounts = (await WC.api.request("/api/accounts")) || [];
            acct = Array.isArray(accounts)
              ? accounts.find((a) => Number(a.id) === acctId)
              : null;
          }
          if (acct) {
            WC.accounts.openEditAccountDialog(acct);
          }
          return;
        }

        if (e.target.closest('[data-action="whatif-test-retirement-age"]')) {
          const effState = P.getEffectiveProjectionsPayload(WC.state.payload);
          const draft = P.syncWhatIfDraftFromDom(effState);
          S.WHAT_IF_DRAWER_OPEN = true;
          if (WC.isStaticDemo?.()) {
            if (!(S.WHAT_IF_DIRTY_KEYS instanceof Set)) S.WHAT_IF_DIRTY_KEYS = new Set();
            S.WHAT_IF_DIRTY_KEYS.add("retirement_planning_mode");
            if (draft) {
              draft.retirement_planning_mode = "solve_age";
            }
            rerenderProjectionsTab();
            const modeSel = document.getElementById("whatif-planning-mode");
            if (modeSel) modeSel.value = "solve_age";
            const errEl = document.getElementById("what-if-error");
            if (errEl) {
              errEl.hidden = true;
              errEl.textContent = "";
            }
            let reqPayload;
            try {
              reqPayload = P.buildWhatIfRequestPayload(effState);
              reqPayload.retirement_planning_mode = "solve_age";
            } catch (valErr) {
              if (errEl) {
                errEl.textContent = valErr.message || String(valErr);
                errEl.hidden = false;
              } else {
                showNotice(valErr.message || String(valErr), true);
              }
              return;
            }
            await executeWhatIfRequest(reqPayload);
            const modeAfter = document.getElementById("whatif-planning-mode");
            if (modeAfter && typeof modeAfter.focus === "function") {
              modeAfter.focus();
            }
            return;
          }
          rerenderProjectionsTab();
          const retEl = document.getElementById("whatif-ret-age");
          const spEl = document.getElementById("whatif-annual-spend");
          const retInp =
            (retEl && !retEl.disabled && retEl) ||
            (spEl && !spEl.disabled && spEl) ||
            document.getElementById("whatif-planning-mode");
          if (retInp && typeof retInp.focus === "function") {
            retInp.focus();
          }
          return;
        }

        const dpPrecBtn = e.target.closest("#btn-proj-dp-precision");
        if (dpPrecBtn) {
          if (dpPrecBtn.disabled) return;
          const effBefore = P.getEffectiveProjectionsPayload(WC.state.payload);
          P.syncWhatIfDraftFromDom(effBefore);
          const activeOvr = P.getActiveBackendOverrides(WC.state.payload);
          const effDecBefore = effBefore?.widgets?.decumulation_tax_projection;
          const needDashHigh =
            Boolean(effDecBefore?.dp_can_refine) &&
            String(effDecBefore?.dp_precision || "standard") !== "high";
          const hadActiveWhatIf = Boolean(
            WC.state.whatIfResult && WC.state.whatIfResult.what_if && WC.state.whatIfResult.baseline
          );
          let wiReqPayload = null;
          if (hadActiveWhatIf) {
            try {
              wiReqPayload = {
                ...P.buildWhatIfRequestPayload(effBefore),
                dp_precision: "high",
              };
            } catch (valErr) {
              showNotice(valErr.message || String(valErr), true);
              return;
            }
          }
          const params = new URLSearchParams({
            ...activeOvr,
            dp_precision: "high",
          });
          let wasCancelled = false;
          let completedRes = null;
          let completedWiRes = null;
          try {
            await withGlobalBusy(
              "Running high-precision tax & healthcare pass…",
              async ({ signal } = {}) => {
                if (needDashHigh) {
                  const res = await WC.api.request(`/api/dashboard?${params.toString()}`, {
                    signal,
                  });
                  if (!res || res.cancelled) {
                    wasCancelled = true;
                    return;
                  }
                  completedRes = res;
                }
                if (hadActiveWhatIf && wiReqPayload) {
                  const wiRes = await WC.api.request("/api/projections/what-if", {
                    method: "POST",
                    body: JSON.stringify(wiReqPayload),
                    signal,
                  });
                  if (!wiRes || wiRes.cancelled) {
                    wasCancelled = true;
                    return;
                  }
                  completedWiRes = wiRes;
                }
              },
              { cancellable: true }
            );
          } catch (err) {
            if (
              err &&
              (err.name === "AbortError" || String(err.message || "").includes("aborted"))
            ) {
              wasCancelled = true;
            } else {
              throw err;
            }
          }
          if (wasCancelled) {
            showNotice("Cancelled high-precision pass — kept current projection.", false);
            return;
          }
          if (completedRes && completedRes.widgets) {
            if (Object.keys(activeOvr).length === 0) {
              WC.state.payload = completedRes;
              WC.state.projectionsPreviewPayload = null;
              if (completedRes.system_state?.state_revision !== undefined) {
                WC.ui.applyLocalRevisionNumber?.(completedRes.system_state.state_revision);
              }
              for (const handlers of WC.getRegisteredTabs()) {
                if (handlers && typeof handlers.onStateUpdated === "function") {
                  await handlers.onStateUpdated({
                    resetDirtyForms: false,
                    payload: completedRes,
                  });
                }
              }
            } else {
              WC.state.projectionsPreviewPayload = completedRes;
            }
          }
          if (completedWiRes) {
            WC.state.whatIfResult = completedWiRes;
            WC.state.whatIfSourceRevision = Number(
              (completedRes || WC.state.payload)?.system_state?.state_revision ||
                WC.state.revision ||
                1
            );
          }
          if (completedRes && completedRes.widgets && Object.keys(activeOvr).length === 0) {
            WC.renderAll();
          } else if ((completedRes && completedRes.widgets) || completedWiRes) {
            rerenderProjectionsTab();
          }
          if ((completedRes && completedRes.widgets) || completedWiRes) {
            showNotice("High-precision tax & healthcare pass active.", false);
          }
          return;
        }

        if (e.target.closest("#btn-toggle-what-if-drawer")) {
          P.syncWhatIfDraftFromDom(P.getEffectiveProjectionsPayload(WC.state.payload));
          S.WHAT_IF_DRAWER_OPEN = !S.WHAT_IF_DRAWER_OPEN;
          rerenderProjectionsTab();
          if (S.WHAT_IF_DRAWER_OPEN) {
            const spInp = document.getElementById("whatif-annual-spend");
            const swrInp = document.getElementById("whatif-swr");
            const retInp = document.getElementById("whatif-ret-age");
            const firstInp =
              (spInp && !spInp.disabled && spInp) ||
              (swrInp && !swrInp.disabled && swrInp) ||
              (retInp && !retInp.disabled && retInp) ||
              document.getElementById("whatif-planning-mode");
            if (firstInp && typeof firstInp.focus === "function") firstInp.focus();
          }
          return;
        }

        if (e.target.closest("#btn-what-if-reset")) {
          S.WHAT_IF_DRAFT = null;
          S.WHAT_IF_DIRTY_KEYS = new Set();
          WC.state.whatIfResult = null;
          WC.state.whatIfSourceRevision = 0;
          rerenderProjectionsTab();
          return;
        }

        if (e.target.closest("#btn-run-what-if")) {
          const errEl = document.getElementById("what-if-error");
          if (errEl) {
            errEl.hidden = true;
            errEl.textContent = "";
          }
          let reqPayload;
          try {
            reqPayload = P.buildWhatIfRequestPayload(
              P.getEffectiveProjectionsPayload(WC.state.payload)
            );
          } catch (valErr) {
            if (errEl) {
              errEl.textContent = valErr.message || String(valErr);
              errEl.hidden = false;
            } else {
              showNotice(valErr.message || String(valErr), true);
            }
            return;
          }
          await executeWhatIfRequest(reqPayload);
          return;
        }

        if (e.target.closest("#btn-what-if-apply")) {
          if (!WC.state.whatIfResult) return;
          let reqPayload;
          try {
            reqPayload = P.buildWhatIfRequestPayload(
              P.getEffectiveProjectionsPayload(WC.state.payload)
            );
          } catch (valErr) {
            showNotice(valErr.message || String(valErr), true);
            return;
          }
          const profVer = WC.state.payload?.user_profile?.version;
          if (profVer) {
            reqPayload.expected_version = Number(profVer);
          }
          await withGlobalBusy("Applying What-If scenario to plan…", async () => {
            const applyRes = await WC.api.request("/api/projections/what-if/apply", {
              method: "POST",
              body: JSON.stringify(reqPayload),
            });
            if (applyRes?.created_capex_item) {
              S.CAPEX_ACCORDION_OPEN = true;
            }
            const applyNotes = Array.isArray(applyRes?.persistence_notes)
              ? applyRes.persistence_notes
              : [];
            S.WHAT_IF_DRAFT = null;
            S.WHAT_IF_DIRTY_KEYS?.clear?.();
            WC.state.whatIfResult = null;
            WC.state.whatIfSourceRevision = 0;
            S.WHAT_IF_DRAWER_OPEN = false;
            await WC.api.refreshDashboard({ resetDirtyForms: true });
            showNotice(
              applyNotes.length > 0
                ? `Applied What-If changes: ${applyNotes.join(" ")}`
                : "Applied What-If changes to your household plan.",
              false
            );
          });
          return;
        }

        if (e.target.closest("#btn-what-if-save-datafile")) {
          if (!WC.state.whatIfResult) return;
          let reqPayload;
          try {
            reqPayload = P.buildWhatIfRequestPayload(
              P.getEffectiveProjectionsPayload(WC.state.payload)
            );
          } catch (valErr) {
            showNotice(valErr.message || String(valErr), true);
            return;
          }
          const activeName = String(
            WC.state.payload?.datafiles?.active_display_name || "My Household"
          );
          if (typeof WC.ui.openDatafileManageModal === "function") {
            WC.ui.openDatafileManageModal("whatif_save", {
              suggestedName: `${activeName} What-If`,
              onSaveWhatIf: async (newDisplayName) => {
                await withGlobalBusy(`Saving "${newDisplayName}"…`, async () => {
                  const saveRes = await WC.api.request("/api/projections/what-if/save-datafile", {
                    method: "POST",
                    body: JSON.stringify({
                      new_display_name: newDisplayName,
                      ...reqPayload,
                    }),
                  });
                  const saveNotes = Array.isArray(saveRes?.persistence_notes)
                    ? saveRes.persistence_notes
                    : [];
                  S.WHAT_IF_DRAFT = null;
                  S.WHAT_IF_DIRTY_KEYS?.clear?.();
                  WC.state.whatIfResult = null;
                  WC.state.whatIfSourceRevision = 0;
                  S.WHAT_IF_DRAWER_OPEN = false;
                  showNotice(
                    saveNotes.length > 0
                      ? `Saved and switched to What-If data file "${newDisplayName}": ${saveNotes.join(" ")}`
                      : `Saved and switched to What-If data file "${newDisplayName}".`,
                    false
                  );
                });
              },
            });
          }
          return;
        }

        const drillTaxBtn = e.target.closest("[data-drill-tax-action]");
        if (drillTaxBtn) {
          const filterSpec = drillTaxBtn.getAttribute("data-drill-tax-action") || "";
          if (filterSpec && typeof WC.ui?.drillToRegisterFilter === "function") {
            await WC.ui.drillToRegisterFilter(filterSpec);
          }
          return;
        }

        const rmdTaxBtn = e.target.closest("[data-rmd-tax-mode]");
        if (rmdTaxBtn) {
          S.STAGE5_RMD_SCENARIO =
            rmdTaxBtn.getAttribute("data-rmd-tax-mode") === "no_conversions"
              ? "no_conversions"
              : "optimal";
          rerenderProjectionsTab();
          return;
        }

        if (e.target.closest("#btn-export-projections-csv")) {
          const effPayload = P.getEffectiveProjectionsPayload(WC.state.payload);
          const lcDet = effPayload?.widgets?.lifecycle_telemetry?.stage_detection || {};
          const activeStage = Number(
            effPayload?.widgets?.lifecycle_telemetry?.active_stage || lcDet.stage || 1
          );
          const isStage5NoConv =
            activeStage === 5 && S.STAGE5_RMD_SCENARIO === "no_conversions";
          const taxModeParam =
            S.CONE_TAX_MODE === "naive" || isStage5NoConv ? "no_conversions" : "optimal";
          const dolModeParam = P.isNominalDollarsMode(effPayload) ? "nominal" : "real";
          const activeCsvOvr = P.getActiveBackendOverrides(WC.state.payload);
          if (effPayload?.widgets?.decumulation_tax_projection?.dp_precision === "high") {
            activeCsvOvr.dp_precision = "high";
          }
          const params = new URLSearchParams({
            tax_mode: taxModeParam,
            dollars_mode: dolModeParam,
            ...activeCsvOvr,
          });
          await withGlobalBusy("Exporting projections schedule CSV…", async () => {
            await WC.api.downloadCsv(
              `/api/export/projections-schedule.csv?${params.toString()}`,
              `ebenezer_projections_${taxModeParam}_${dolModeParam}.csv`
            );
          });
          showNotice("Exported projections schedule CSV.", false);
          return;
        }

        const resetProjOvrBtn = e.target.closest(
          "#btn-proj-override-reset, [data-action='reset-proj-overrides']"
        );
        if (resetProjOvrBtn) {
          P.resetOverrides();
          rerenderProjectionsTab();
          return;
        }

        const saveProjOvrBtn = e.target.closest(
          "#btn-proj-override-save, [data-action='save-proj-overrides']"
        );
        if (saveProjOvrBtn) {
          const active = P.getActiveBackendOverrides(WC.state.payload);
          const toSave = {};
          if (active.retirement_return_basis) {
            toSave.retirement_return_basis = active.retirement_return_basis;
          }
          if (active.optimization_goal) {
            toSave.optimization_goal = active.optimization_goal;
          }
          S.PROJ_OVERRIDES.retirement_return_basis = null;
          S.PROJ_OVERRIDES.optimization_goal = null;
          if (Object.keys(toSave).length > 0) {
            await patchProfileField(toSave, "Saving projection settings to profile…");
            showNotice("Saved projection settings to your profile.", false);
          } else {
            rerenderProjectionsTab();
          }
          return;
        }

        const resetStageBtn = e.target.closest(
          "#btn-reset-stage-override, [data-reset-stage-override]"
        );
        if (resetStageBtn) {
          await patchProfileField(
            { stage_override: 0 },
            "Returning to auto-detected life stage…"
          );
          showNotice("Returned to your profile's auto-detected life stage.", false);
          return;
        }

        const dismissNoticeBtn = e.target.closest("[data-dismiss-transition-notice]");
        if (dismissNoticeBtn) {
          const acknowledgedStage = Number(
            dismissNoticeBtn.getAttribute("data-dismiss-transition-notice") || 0
          );
          await patchProfileField(
            { last_seen_auto_stage: acknowledgedStage },
            "Acknowledging life stage transition…"
          );
          showNotice("Acknowledged life stage transition.", false);
          return;
        }

        const scaleBtn = e.target.closest("[data-proj-scale]");
        if (scaleBtn) {
          S.PROJECTIONS_CHART_SCALE =
            scaleBtn.getAttribute("data-proj-scale") === "linear" ? "linear" : "log";
          rerenderProjectionsTab();
          return;
        }

        const coneTaxBtn = e.target.closest("[data-cone-tax-mode]");
        if (coneTaxBtn) {
          S.CONE_TAX_MODE =
            coneTaxBtn.getAttribute("data-cone-tax-mode") === "naive" ? "naive" : "optimal";
          grid.querySelectorAll("[data-cone-tax-mode]").forEach((btn) => {
            const isAct = btn.getAttribute("data-cone-tax-mode") === S.CONE_TAX_MODE;
            btn.classList.toggle("is-active", isAct);
            btn.setAttribute("aria-pressed", String(isAct));
          });
          const payload = P.getEffectiveProjectionsPayload(WC.state.payload);
          if (payload) {
            P.mountDecumulationMosaicCharts(
              payload.widgets?.decumulation_tax_projection || {},
              payload
            );
          }
          return;
        }

        const spendModeBtn = e.target.closest("[data-spending-mode]");
        if (spendModeBtn) {
          S.SPENDING_CHART_MODE =
            spendModeBtn.getAttribute("data-spending-mode") === "investments"
              ? "investments"
              : "total";
          rerenderProjectionsTab();
          return;
        }

        const swrPolBtn = e.target.closest("[data-swr-matrix-policy]");
        if (swrPolBtn) {
          S.SWR_MATRIX_POLICY_OVERRIDE =
            swrPolBtn.getAttribute("data-swr-matrix-policy") === "dynamic" ? "dynamic" : "fixed";
          rerenderProjectionsTab();
          return;
        }

        if (e.target.closest("#btn-open-add-capex")) {
          await P.openAddCapexDialog();
          return;
        }

        const completeCapexBtn = e.target.closest("[data-complete-capex]");
        if (completeCapexBtn) {
          const itemId = Number(completeCapexBtn.getAttribute("data-complete-capex"));
          const expVer = Number(completeCapexBtn.getAttribute("data-expected-version") || 0);
          if (itemId > 0) {
            await P.completeCapexItemById(itemId, {
              expectedVersion: expVer > 0 ? expVer : null,
            });
          }
          return;
        }

        const editCapexBtn = e.target.closest("[data-edit-capex]");
        if (editCapexBtn) {
          const itemId = Number(editCapexBtn.getAttribute("data-edit-capex"));
          await P.openEditCapexDialogById(itemId);
          return;
        }

        const toggleCapexBtn = e.target.closest("[data-toggle-capex-retired]");
        if (toggleCapexBtn) {
          const itemId = toggleCapexBtn.getAttribute("data-toggle-capex-retired");
          const expVer = Number(toggleCapexBtn.getAttribute("data-expected-version") || 0);
          const currentlyRetired =
            toggleCapexBtn.getAttribute("data-currently-retired") === "true";
          const patchBody = { is_retired: !currentlyRetired };
          if (expVer > 0) patchBody.expected_version = expVer;
          await withGlobalBusy("Updating big purchase schedule…", async () => {
            try {
              await WC.api.request(`/api/capex/${encodeURIComponent(itemId)}`, {
                method: "PATCH",
                body: JSON.stringify(patchBody),
              });
              S.CAPEX_ACCORDION_OPEN = true;
              await P.refreshAfterCapexMutation({ resetDirtyForms: false });
              showNotice(
                !currentlyRetired ? "Paused big purchase item." : "Resumed big purchase item.",
                false
              );
            } catch (err) {
              if (err && err.status === 409) {
                await P.refreshAfterCapexMutation({ resetDirtyForms: false });
              }
              throw err;
            }
          });
          return;
        }

        const delCapexBtn = e.target.closest("[data-delete-capex]");
        if (delCapexBtn) {
          const itemId = delCapexBtn.getAttribute("data-delete-capex");
          const itemName = delCapexBtn.getAttribute("data-capex-name") || "this item";
          const expVerRaw = delCapexBtn.getAttribute("data-expected-version");
          await P.deleteCapexItemWithConfirm({
            itemId,
            itemName,
            expectedVersion: expVerRaw ? Number(expVerRaw) : null,
            closeDialog: false,
            noticeMessage: "Deleted big purchase item.",
          });
        }
      })
    );
  }

  function openCapexAccordion() {
    S.CAPEX_ACCORDION_OPEN = true;
    const capexAcc = document.getElementById("capex-accordion");
    if (capexAcc && capexAcc.tagName === "DETAILS") {
      capexAcc.open = true;
    }
  }

  WC.registerTab("projections", {
    init,
    renderGrid: P.renderGrid,
    mountCharts: P.mountCharts,
    openCapexAccordion,
    onStateUpdated: P.onStateUpdated,
    resetOverrides: P.resetOverrides,
    shouldDeferBackgroundRefresh: () => Boolean(S.SS_SWEEP_STREAMING),
  });

  P.rerenderProjectionsTab = rerenderProjectionsTab;
  P.executeWhatIfRequest = executeWhatIfRequest;
  P.patchProfileField = patchProfileField;
  P.openCapexAccordion = openCapexAccordion;
})();
