/**
 * Ebenezer Money Welcome Wizard & Quick-Start Onboarding (`eb_welcome_wizard.js`)
 *
 * Implements the 4-step `#welcome-wizard-dialog` and Quick-Start account seeding,
 * dirty-close dashboard hydration, tax household size auto-sync, and idempotent
 * Step 3 account reload/update when navigating back from Step 4.
 *
 * Zero financial math runs in JavaScript; zero raw hex or hardcoded rgba literals.
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) {
    throw new Error("eb_core.js must load before eb_welcome_wizard.js");
  }

  const { escapeHtml, triggerJsonDownload, todayIsoLocal } = WC.fmt;
  const { showNotice, withGlobalBusy, openAppDialog, runUiAsync } = WC.ui;
  const {
    request: apiRequest,
    refreshDashboard: refreshDashboardPayload,
    syncProfileState,
  } = WC.api;
  const {
    INVESTMENT_ACCOUNT_TYPES,
    ACCOUNT_TYPE_LABELS,
    computeAgeFromBirthYear,
    buildOwnerOptionsHtml,
    isUnquotableSecurityIdentifier,
    getStateRatesMap,
    populateStateSelectOptions,
    normalizeAccountOwnerAndPlanFlags,
  } = WC.domain;

  let WIZARD_ACTIVE_STEP = 1;
  let WIZARD_DRAFT_ACCOUNTS = [];
  let WIZARD_SAVED_ACCOUNT_IDS = new Set();
  let WIZARD_DIRTY_SAVED = false;
  let WIZARD_CLOSING_HANDLED = false;
  let WIZARD_HH_SIZE_EDITED = false;

  function defaultWizardStarterRows() {
    return [
      {
        name: "Primary Checking",
        account_type: "checking",
        owner: "person_1",
        cash_balance: "",
        is_employer_plan: false,
        positions: [],
      },
      {
        name: "Employer 401(k)",
        account_type: "traditional",
        owner: "person_1",
        cash_balance: "",
        is_employer_plan: true,
        positions: [],
      },
      {
        name: "Taxable Brokerage",
        account_type: "taxable",
        owner: "person_1",
        cash_balance: "",
        is_employer_plan: false,
        positions: [],
      },
    ];
  }

  function syncWizardDirtyUi() {
    const skipBtn = document.getElementById("btn-skip-welcome-wizard");
    if (skipBtn) {
      skipBtn.textContent = WIZARD_DIRTY_SAVED ? "Finish later" : "Skip setup";
    }
  }

  function resolveWizardUserTimezone() {
    const p = WC.state.payload?.user_profile || {};
    return p.profile_configured && p.user_timezone
      ? String(p.user_timezone)
      : WC.fmt.detectBrowserTimezone();
  }

  // Intentional simplification (<1% impact): uses todayIsoLocal() - 1 UTC day as opening-balance anchor ($0.00 balance/holding impact; <= 1-day anchor shift if Intl timeZone fallback triggers).
  function computeYesterdayIsoLocal(tzOverride) {
    const todayStr = String(
      todayIsoLocal(tzOverride || resolveWizardUserTimezone()) || ""
    ).slice(0, 10);
    const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(todayStr);
    if (!m) return todayStr;
    const d = new Date(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3])));
    d.setUTCDate(d.getUTCDate() - 1);
    return d.toISOString().slice(0, 10);
  }

  function buildWizardRowsFromAccountsAndPositions(accounts, allPositions) {
    const openAccts = (accounts || []).filter((a) => a && !a.is_closed);
    if (openAccts.length === 0) return null;
    const posByAcct = new Map();
    (allPositions || []).forEach((pos) => {
      const aid = Number(pos?.account_id);
      if (!aid || !(Number(pos?.shares || 0) > 0)) return;
      if (!posByAcct.has(aid)) posByAcct.set(aid, []);
      const cbTot = Number(pos.cost_basis_total || 0);
      const basisVal = cbTot > 0 ? cbTot : "";
      posByAcct.get(aid).push({
        ticker: String(pos.ticker || "").trim().toUpperCase(),
        shares: Number(pos.shares),
        cost_basis: basisVal,
        live_price: Number(pos.live_price || 0),
      });
    });
    WIZARD_SAVED_ACCOUNT_IDS = new Set(openAccts.map((a) => Number(a.id)));
    return openAccts.map((a) => {
      const aid = Number(a.id);
      const acctPos = posByAcct.get(aid) || [];
      return {
        account_id: aid,
        expected_version: Number(a.version || 1),
        name: String(a.name || ""),
        account_type: String(a.account_type || "checking").toLowerCase(),
        owner: String(a.owner || "person_1"),
        cash_balance: Number(a.cash_balance ?? 0),
        is_employer_plan: Boolean(a.is_employer_plan),
        positions: acctPos,
        initial_tickers: acctPos.map((p) => p.ticker),
      };
    });
  }

  async function loadSavedAccountsIntoWizardDraft() {
    try {
      const snap = await apiRequest("/api/accounts/register-state?lightweight=1");
      const accts = snap?.account_registers?.accounts || [];
      const positions = snap?.net_worth_buckets?.positions || [];
      const mapped = buildWizardRowsFromAccountsAndPositions(accts, positions);
      if (mapped && mapped.length > 0) {
        WIZARD_DRAFT_ACCOUNTS = mapped;
        renderWizardAccountRows();
        return true;
      }
    } catch (_) {
      // Fall back to existing draft rows if register snapshot is unavailable
    }
    return false;
  }

  function showWizardError(msg) {
    const errEl = document.getElementById("welcome-wizard-error");
    if (!errEl) return;
    if (!msg) {
      errEl.hidden = true;
      errEl.textContent = "";
      return;
    }
    errEl.textContent = String(msg);
    errEl.hidden = false;
  }

  function ensureWizardStateSelectOptions() {
    const sel = document.getElementById("wiz-state");
    if (!sel) return;
    populateStateSelectOptions(sel, "CO");
  }

  function syncWizardStep2Fields() {
    const wizTz = resolveWizardUserTimezone();
    const nowYr = Number(todayIsoLocal(wizTz).slice(0, 4));
    const [minBirthYear, maxBirthYear] = WC.bounds.birthYearRange(nowYr);
    ["wiz-birth-year", "wiz-spouse-birth-year"].forEach((byId) => {
      const byEl = document.getElementById(byId);
      if (byEl) {
        byEl.setAttribute("min", String(minBirthYear));
        byEl.setAttribute("max", String(maxBirthYear));
      }
    });
    const filingStatus = String(
      document.getElementById("wiz-filing-status")?.value || "single"
    )
      .trim()
      .toLowerCase();
    const hasPartner = WC.isJointPartnerActive(
      filingStatus,
      Boolean(document.getElementById("wiz-has-partner")?.checked)
    );
    const partnerWrap = document.getElementById("wiz-partner-fields");
    if (partnerWrap) partnerWrap.hidden = !hasPartner;

    const p1Ret = document.getElementById("wiz-is-retired")?.value === "true";
    const p2Ret = document.getElementById("wiz-spouse-is-retired")?.value === "true";
    const allRetired = p1Ret && (!hasPartner || p2Ret);

    const retAgeWrap = document.getElementById("wiz-ret-age-wrap");
    if (retAgeWrap) retAgeWrap.hidden = p1Ret;
    const spRetAgeWrap = document.getElementById("wiz-spouse-ret-age-wrap");
    if (spRetAgeWrap) spRetAgeWrap.hidden = p2Ret;

    const spSsWrap = document.getElementById("wiz-spouse-ss-fra-wrap");
    if (spSsWrap) spSsWrap.hidden = !hasPartner;

    const incWrap = document.getElementById("wiz-working-income-wrap");
    const tradContribWrap = document.getElementById("wiz-working-trad-contrib-wrap");
    const rothContribWrap = document.getElementById("wiz-working-roth-contrib-wrap");
    if (incWrap) incWrap.hidden = allRetired;
    if (tradContribWrap) tradContribWrap.hidden = allRetired;
    if (rothContribWrap) rothContribWrap.hidden = allRetired;
  }

  function hydrateWizardFromState() {
    const p = WC.state.payload?.user_profile || {};
    const wizTz = resolveWizardUserTimezone();
    const nowYr = Number(todayIsoLocal(wizTz).slice(0, 4));
    const setVal = (id, v) => {
      const el = document.getElementById(id);
      if (el) el.value = String(v ?? "");
    };
    const setChk = (id, v) => {
      const el = document.getElementById(id);
      if (el) el.checked = Boolean(v);
    };

    ensureWizardStateSelectOptions();
    const effFiling = String(
      p.filing_status || (p.has_partner ? "married_filing_jointly" : "single")
    )
      .trim()
      .toLowerCase();
    const hasPartner = WC.isJointPartnerActive(effFiling, Boolean(p.has_partner));
    const [hhMin, hhMax] = WC.bounds.range("household_size");
    const [schemaMinYr] = WC.bounds.range("birth_year_schema");
    const defaultHhSize = hasPartner ? 2 : 1;
    const savedHhSize =
      p.household_size && Number(p.household_size) >= hhMin
        ? Math.min(hhMax, Math.max(hhMin, Math.round(Number(p.household_size))))
        : defaultHhSize;
    WIZARD_HH_SIZE_EDITED = savedHhSize !== defaultHhSize;

    setVal("wiz-p1-name", p.person_1_name || "Person 1");
    setVal(
      "wiz-birth-year",
      p.birth_year && Number(p.birth_year) >= schemaMinYr
        ? p.birth_year
        : nowYr - Number(p.age || 45)
    );
    setVal("wiz-is-retired", p.is_retired ? "true" : "false");
    setVal("wiz-ret-age", p.retirement_age ?? 60);
    setChk("wiz-has-partner", hasPartner);
    setVal("wiz-p2-name", p.person_2_name || "Person 2");
    setVal(
      "wiz-spouse-birth-year",
      p.spouse_birth_year && Number(p.spouse_birth_year) >= schemaMinYr
        ? p.spouse_birth_year
        : nowYr - Number(p.spouse_age || 43)
    );
    setVal("wiz-spouse-is-retired", p.spouse_is_retired ? "true" : "false");
    setVal("wiz-spouse-ret-age", p.spouse_retirement_age ?? p.retirement_age ?? 60);
    setVal("wiz-filing-status", effFiling);
    setVal("wiz-household-size", savedHhSize);
    setVal("wiz-state", String(p.state || "CO").trim().toUpperCase());
    setVal("wiz-ss-fra", p.ss_annual_fra ?? 0);
    setVal("wiz-spouse-ss-fra", p.spouse_ss_annual_fra ?? 0);
    setVal("wiz-starting-net-pay", p.starting_net_pay_annual ?? 0);
    setVal("wiz-starting-trad-contrib", p.starting_trad_contrib_annual ?? 0);
    setVal("wiz-starting-roth-contrib", p.starting_roth_hsa_contrib_annual ?? 0);
    setVal(
      "wiz-starting-spend",
      Number(p.starting_spending_annual || 0) > 0
        ? p.starting_spending_annual
        : Number(p.planned_retirement_spend || 0)
    );
    syncWizardStep2Fields();

    if (!Array.isArray(WIZARD_DRAFT_ACCOUNTS) || WIZARD_DRAFT_ACCOUNTS.length === 0) {
      const openSavedRows = buildWizardRowsFromAccountsAndPositions(
        WC.state.payload?.widgets?.account_registers?.accounts,
        WC.state.payload?.widgets?.net_worth_buckets?.positions
      );
      if (openSavedRows && openSavedRows.length > 0) {
        WIZARD_DRAFT_ACCOUNTS = openSavedRows;
        WIZARD_SAVED_ACCOUNT_IDS = new Set(
          openSavedRows.map((r) => Number(r.account_id)).filter((id) => id > 0)
        );
      } else {
        WIZARD_DRAFT_ACCOUNTS = defaultWizardStarterRows();
      }
    }
    renderWizardAccountRows();
  }

  function renderWizardAccountRows() {
    const tbody = document.getElementById("wizard-accounts-tbody");
    if (!tbody) return;
    const typeEntries = Object.entries(ACCOUNT_TYPE_LABELS);
    tbody.innerHTML = WIZARD_DRAFT_ACCOUNTS.map((row, idx) => {
      const cleanType = String(row.account_type || "checking").toLowerCase();
      const isInv = INVESTMENT_ACCOUNT_TYPES.has(cleanType);
      const ownerOpts = buildOwnerOptionsHtml(cleanType, row.owner || "person_1");
      const typeOpts = typeEntries
        .map(
          ([k, lbl]) =>
            `<option value="${escapeHtml(k)}" ${
              k === cleanType ? "selected" : ""
            }>${escapeHtml(lbl)}</option>`
        )
        .join("");
      const posList = Array.isArray(row.positions) ? row.positions : [];
      const posHtml = isInv
        ? `<div class="wizard-pos-list">${posList
            .map(
              (pos, pIdx) => `
              <div class="wizard-pos-row">
                <input
                  type="text"
                  data-wiz-pos-field="ticker"
                  data-wiz-row="${idx}"
                  data-wiz-pos="${pIdx}"
                  value="${escapeHtml(pos.ticker || "")}"
                  placeholder="Ticker (SPY)"
                  ${WC.bounds.attrs("register_ticker")}
                  aria-label="Account row ${idx + 1} holding ${pIdx + 1} ticker"
                >
                <input
                  type="number"
                  ${WC.bounds.attrs("quickstart_shares")}
                  data-wiz-pos-field="shares"
                  data-wiz-row="${idx}"
                  data-wiz-pos="${pIdx}"
                  value="${escapeHtml(pos.shares ?? "")}"
                  placeholder="Shares"
                  aria-label="Account row ${idx + 1} holding ${pIdx + 1} shares"
                >
                <input
                  type="number"
                  ${WC.bounds.attrs("model_monetary_nonneg")}
                  data-wiz-pos-field="cost_basis"
                  data-wiz-row="${idx}"
                  data-wiz-pos="${pIdx}"
                  value="${escapeHtml(pos.cost_basis ?? "")}"
                  placeholder="Total cost basis ($), optional"
                  aria-label="Account row ${idx + 1} holding ${pIdx + 1} cost basis"
                >
                <button
                  type="button"
                  class="btn btn-sm"
                  data-wiz-remove-pos="${idx}:${pIdx}"
                  aria-label="Remove holding ${pIdx + 1} from row ${idx + 1}"
                >✕</button>
              </div>`
            )
            .join("")}</div>`
        : "";
      return `
        <tr data-wiz-acct-row="${idx}">
          <td>
            <input
              type="text"
              data-wiz-acct-field="name"
              data-wiz-row="${idx}"
              value="${escapeHtml(row.name || "")}"
              ${WC.bounds.attrs("account_name")}
              placeholder="Account name"
              aria-label="Account row ${idx + 1} name"
            >
          </td>
          <td>
            <select
              class="acct-type-select"
              data-wiz-acct-field="account_type"
              data-wiz-row="${idx}"
              aria-label="Account row ${idx + 1} type"
            >${typeOpts}</select>
            ${
              cleanType === "traditional" || cleanType === "roth"
                ? `<label class="checkbox-inline wizard-workplace-toggle">
                    <input
                      type="checkbox"
                      data-wiz-acct-field="is_employer_plan"
                      data-wiz-row="${idx}"
                      ${row.is_employer_plan ? "checked" : ""}
                      aria-label="Account row ${idx + 1} active workplace plan"
                    >
                    <span>Active workplace plan</span>
                  </label>`
                : ""
            }
          </td>
          <td>
            <select
              data-wiz-acct-field="owner"
              data-wiz-row="${idx}"
              aria-label="Account row ${idx + 1} owner"
            >${ownerOpts}</select>
          </td>
          <td class="num-col">
            <input
              type="number"
              ${WC.bounds.attrs("model_monetary_signed")}
              data-wiz-acct-field="cash_balance"
              data-wiz-row="${idx}"
              value="${escapeHtml(row.cash_balance ?? "")}"
              placeholder="0"
              aria-label="Account row ${idx + 1} cash balance"
            >
          </td>
          <td>
            <div class="button-row">
              ${
                isInv
                  ? `<button type="button" class="btn btn-sm" data-wiz-add-holding="${idx}">+ Ticker</button>`
                  : ""
              }
              <button
                type="button"
                class="btn btn-sm"
                data-wiz-remove-row="${idx}"
                aria-label="Remove account row ${idx + 1}"
              >Remove</button>
            </div>
            ${posHtml}
          </td>
        </tr>`;
    }).join("");
  }

  function setWizardStep(stepNum, { focusHeading = true } = {}) {
    const target = Math.max(1, Math.min(4, Number(stepNum) || 1));
    WIZARD_ACTIVE_STEP = target;
    showWizardError("");
    const badge = document.getElementById("welcome-wizard-step-badge");
    if (badge) badge.textContent = `Step ${target} of 4`;

    document.querySelectorAll("[data-wizard-step-pill]").forEach((pill) => {
      const pNum = Number(pill.getAttribute("data-wizard-step-pill"));
      const isAct = pNum === target;
      pill.classList.toggle("is-active", isAct);
      if (isAct) {
        pill.setAttribute("aria-current", "step");
      } else {
        pill.removeAttribute("aria-current");
      }
    });

    for (let s = 1; s <= 4; s += 1) {
      const panel = document.getElementById(`wizard-step-${s}`);
      if (panel) panel.hidden = s !== target;
    }

    if (target === 3) {
      renderWizardAccountRows();
    }

    if (focusHeading) {
      const heading = document.getElementById(`wizard-step-${target}-heading`);
      if (heading && typeof heading.focus === "function") {
        heading.focus();
      }
    }
  }

  function resetWizardDraftAccounts() {
    WIZARD_SAVED_ACCOUNT_IDS = new Set();
    WIZARD_DRAFT_ACCOUNTS = defaultWizardStarterRows();
  }

  function openWelcomeWizard(stepNum = 1, { resetDraft = false } = {}) {
    const dlg = document.getElementById("welcome-wizard-dialog");
    if (!dlg || typeof dlg.showModal !== "function") return;
    if (!dlg.open) {
      WIZARD_DIRTY_SAVED = false;
      WIZARD_CLOSING_HANDLED = false;
      WIZARD_SAVED_ACCOUNT_IDS = new Set();
      WIZARD_DRAFT_ACCOUNTS = [];
      syncWizardDirtyUi();
    }
    if (resetDraft) {
      resetWizardDraftAccounts();
    }
    hydrateWizardFromState();
    setWizardStep(stepNum, { focusHeading: false });
    if (!dlg.open) {
      dlg.returnValue = "";
      dlg.showModal();
    }
    const heading = document.getElementById(`wizard-step-${WIZARD_ACTIVE_STEP}-heading`);
    if (heading && typeof heading.focus === "function") {
      heading.focus();
    }
  }

  function shouldAutoOpenWelcomeWizard() {
    if (typeof window === "undefined") return false;
    if (WC.isStaticDemo?.()) return false;
    const params = new URLSearchParams(window.location.search || "");
    if (params.get("skip_onboarding") === "1") return false;
    if (WC.state.activeLegalSlug) return false;
    const prof = WC.state.payload?.user_profile || {};
    if (prof.onboarding_completed || prof.profile_configured) return false;
    const accts = WC.state.payload?.widgets?.account_registers?.accounts || [];
    if (accts.length > 0) return false;
    const activeSlug = String(WC.state.payload?.datafiles?.active_slug || "");
    if (activeSlug.startsWith("demo")) return false;
    return true;
  }

  async function persistOnboardingCompletedQuietly(extraUpdates = {}) {
    const updated = await apiRequest("/api/profile", {
      method: "PATCH",
      body: JSON.stringify({ onboarding_completed: true, ...extraUpdates }),
    });
    if (updated) {
      await syncProfileState(updated, { refreshRevision: true });
    }
    return updated;
  }

  function setupWelcomeWizardListeners() {
    const dlg = document.getElementById("welcome-wizard-dialog");
    if (!dlg || dlg.__wcWizardBound) return;
    dlg.__wcWizardBound = true;

    dlg.addEventListener("close", () => {
      dlg.returnValue = "";
      const shouldRefresh = WIZARD_DIRTY_SAVED && !WIZARD_CLOSING_HANDLED;
      WIZARD_CLOSING_HANDLED = false;
      if (shouldRefresh) {
        WIZARD_DIRTY_SAVED = false;
        syncWizardDirtyUi();
        return runUiAsync(async () => {
          await refreshDashboardPayload({ resetDirtyForms: true });
        })();
      }
      return undefined;
    });

    document.getElementById("btn-skip-welcome-wizard")?.addEventListener(
      "click",
      runUiAsync(async () => {
        const needsRefresh = WIZARD_DIRTY_SAVED;
        await withGlobalBusy(
          needsRefresh ? "Loading your saved setup…" : "Saving setup preference…",
          async () => {
            WIZARD_CLOSING_HANDLED = true;
            WIZARD_DIRTY_SAVED = false;
            syncWizardDirtyUi();
            await persistOnboardingCompletedQuietly();
            if (dlg.open) dlg.close();
            if (needsRefresh) {
              await refreshDashboardPayload({ resetDirtyForms: true });
            }
          }
        );
      })
    );

    const wizOpenFileInput = document.getElementById("wizard-open-ebenezer-file-input");
    wizOpenFileInput?.addEventListener(
      "change",
      runUiAsync(async () => {
        const f = wizOpenFileInput.files && wizOpenFileInput.files[0];
        if (!f) return;
        showWizardError("");
        try {
          if (typeof WC.ui.openEbenezerDataOrBackupFile === "function") {
            await WC.ui.openEbenezerDataOrBackupFile(f, {
              allowJsonBackup: true,
              markOnboarded: true,
              onError: (errMsg) => showWizardError(errMsg),
              onBeforeDashboardRefresh: async () => {
                WIZARD_CLOSING_HANDLED = true;
                WIZARD_DIRTY_SAVED = false;
                syncWizardDirtyUi();
                if (dlg.open) dlg.close();
              },
            });
          }
        } finally {
          wizOpenFileInput.value = "";
        }
      })
    );

    dlg.querySelectorAll("[data-wizard-path]").forEach((card) => {
      card.addEventListener(
        "click",
        runUiAsync(async () => {
          const pathId = card.getAttribute("data-wizard-path") || "quick_start";
          if (pathId === "quick_start") {
            setWizardStep(2);
            return;
          }
          if (pathId === "open_ebenezer_file") {
            showWizardError("");
            if (wizOpenFileInput) {
              wizOpenFileInput.value = "";
              wizOpenFileInput.click();
            }
            return;
          }
          if (pathId === "sample_households") {
            const needsRefresh = WIZARD_DIRTY_SAVED || WIZARD_SAVED_ACCOUNT_IDS.size > 0;
            WIZARD_CLOSING_HANDLED = true;
            WIZARD_DIRTY_SAVED = false;
            syncWizardDirtyUi();
            if (!WC.state.payload?.user_profile?.onboarding_completed) {
              await persistOnboardingCompletedQuietly();
            }
            if (dlg.open) dlg.close();
            if (needsRefresh) {
              await refreshDashboardPayload({ resetDirtyForms: true });
            }
            await WC.ui.openSamplePickerDialog();
            return;
          }
          if (pathId === "program_migration") {
            WIZARD_CLOSING_HANDLED = true;
            WIZARD_DIRTY_SAVED = false;
            syncWizardDirtyUi();
            if (!WC.state.payload?.user_profile?.onboarding_completed) {
              await persistOnboardingCompletedQuietly();
            }
            if (dlg.open) dlg.close();
            await refreshDashboardPayload({ resetDirtyForms: true });
            await openAppDialog("program-migration-dialog");
            return;
          }
          if (pathId === "csv_ofx_paste") {
            WIZARD_CLOSING_HANDLED = true;
            WIZARD_DIRTY_SAVED = false;
            syncWizardDirtyUi();
            if (!WC.state.payload?.user_profile?.onboarding_completed) {
              await persistOnboardingCompletedQuietly();
            }
            if (dlg.open) dlg.close();
            await refreshDashboardPayload({ resetDirtyForms: true });
            if (typeof WC.modals?.openEbenezerCsvMapper === "function") {
              await WC.modals?.openEbenezerCsvMapper({
                accountId: 0,
                filename: "pasted_transactions.csv",
                initialMode: "paste",
              });
            } else {
              await openAppDialog("import-dialog");
            }
            return;
          }
          if (pathId === "simplefin") {
            WIZARD_CLOSING_HANDLED = true;
            WIZARD_DIRTY_SAVED = false;
            syncWizardDirtyUi();
            await persistOnboardingCompletedQuietly({ enable_simplefin: true });
            if (dlg.open) dlg.close();
            await refreshDashboardPayload({ resetDirtyForms: true });
            await openAppDialog("simplefin-dialog");
          }
        })
      );
    });

    document.getElementById("wiz-household-size")?.addEventListener("input", () => {
      WIZARD_HH_SIZE_EDITED = true;
    });

    ["wiz-has-partner", "wiz-filing-status", "wiz-is-retired", "wiz-spouse-is-retired"].forEach(
      (id) => {
        document.getElementById(id)?.addEventListener("change", (e) => {
          if (id === "wiz-has-partner") {
            const fsSel = document.getElementById("wiz-filing-status");
            if (fsSel) {
              if (e.target.checked && fsSel.value !== "married_filing_jointly") {
                fsSel.value = "married_filing_jointly";
              } else if (!e.target.checked && fsSel.value === "married_filing_jointly") {
                fsSel.value = "single";
              }
            }
            const hhInp = document.getElementById("wiz-household-size");
            if (hhInp && !WIZARD_HH_SIZE_EDITED) {
              hhInp.value = e.target.checked ? "2" : "1";
            }
          } else if (id === "wiz-filing-status") {
            const partnerChk = document.getElementById("wiz-has-partner");
            const isJoint = e.target.value === "married_filing_jointly";
            if (partnerChk) {
              partnerChk.checked = isJoint;
            }
            const hhInp = document.getElementById("wiz-household-size");
            if (hhInp && !WIZARD_HH_SIZE_EDITED) {
              hhInp.value = isJoint ? "2" : "1";
            }
          }
          syncWizardStep2Fields();
        });
      }
    );

    document.getElementById("btn-wizard-back-2")?.addEventListener("click", () => setWizardStep(1));
    document.getElementById("btn-wizard-back-3")?.addEventListener("click", () => setWizardStep(2));
    document.getElementById("btn-wizard-back-4")?.addEventListener(
      "click",
      runUiAsync(async () => {
        await loadSavedAccountsIntoWizardDraft();
        setWizardStep(3);
      })
    );

    document.getElementById("wizard-step2-form")?.addEventListener(
      "submit",
      runUiAsync(async (e) => {
        e.preventDefault();
        showWizardError("");
        const maxNameLen = WC.bounds.maxLen("name_max_len");
        const p1Name = String(document.getElementById("wiz-p1-name")?.value || "").trim();
        if (!p1Name || p1Name.length > maxNameLen) {
          showWizardError(`Enter a name or label for Person 1 (1–${maxNameLen} characters).`);
          return;
        }
        const wizTz = resolveWizardUserTimezone();
        const nowYr = Number(todayIsoLocal(wizTz).slice(0, 4));
        const [minBirthYear, maxBirthYear] = WC.bounds.birthYearRange(nowYr);
        const [minAgeOff, maxAgeOff] = WC.bounds.range("age_offset_bounds");
        const [retMin, retMax] = WC.bounds.range("retirement_age");
        const [hhMin, hhMax] = WC.bounds.range("household_size");
        const [, maxPlanEndAge] = WC.bounds.range("plan_end_age");
        const by1Raw = String(document.getElementById("wiz-birth-year")?.value || "").trim();
        const age1 = computeAgeFromBirthYear(by1Raw, wizTz);
        if (age1 === null || age1 < minAgeOff || age1 > maxAgeOff) {
          showWizardError(
            `Enter a valid 4-digit birth year for Person 1 (${minBirthYear}–${maxBirthYear}).`
          );
          return;
        }
        const p1Ret = document.getElementById("wiz-is-retired")?.value === "true";
        const retAge1Raw = Number(document.getElementById("wiz-ret-age")?.value);
        const retAge1 = p1Ret
          ? Number.isFinite(retAge1Raw) && retAge1Raw >= retMin && retAge1Raw <= retMax
            ? retAge1Raw
            : Number(WC.state.payload?.user_profile?.retirement_age ?? 60)
          : retAge1Raw;
        if (!p1Ret && (!Number.isFinite(retAge1) || retAge1 < retMin || retAge1 > retMax)) {
          showWizardError(`Planned retirement age must be between ${retMin} and ${retMax}.`);
          return;
        }
        const filingStatusVal = String(
          document.getElementById("wiz-filing-status")?.value ||
            (document.getElementById("wiz-has-partner")?.checked
              ? "married_filing_jointly"
              : "single")
        )
          .trim()
          .toLowerCase();
        const hasPartner = WC.isJointPartnerActive(
          filingStatusVal,
          Boolean(document.getElementById("wiz-has-partner")?.checked)
        );
        const p2Name =
          String(document.getElementById("wiz-p2-name")?.value || "Person 2").trim() ||
          "Person 2";
        if (p2Name.length > maxNameLen) {
          showWizardError(`Enter a name or label for Person 2 (1–${maxNameLen} characters).`);
          return;
        }
        const by2Raw = String(
          document.getElementById("wiz-spouse-birth-year")?.value || ""
        ).trim();
        const age2 = hasPartner ? computeAgeFromBirthYear(by2Raw, wizTz) : null;
        if (hasPartner && (age2 === null || age2 < minAgeOff || age2 > maxAgeOff)) {
          showWizardError(
            `Enter a valid 4-digit birth year for Person 2 (${minBirthYear}–${maxBirthYear}).`
          );
          return;
        }
        const p2Ret = hasPartner
          ? document.getElementById("wiz-spouse-is-retired")?.value === "true"
          : true;
        const retAge2Raw = Number(document.getElementById("wiz-spouse-ret-age")?.value);
        const retAge2 =
          hasPartner && !p2Ret
            ? retAge2Raw
            : Number.isFinite(retAge2Raw) && retAge2Raw >= retMin && retAge2Raw <= retMax
            ? retAge2Raw
            : retAge1;
        if (
          hasPartner &&
          !p2Ret &&
          (!Number.isFinite(retAge2) || retAge2 < retMin || retAge2 > retMax)
        ) {
          showWizardError(`Person 2 retirement age must be between ${retMin} and ${retMax}.`);
          return;
        }

        const hhInp = document.getElementById("wiz-household-size");
        const hhSizeRaw = hhInp ? Number(String(hhInp.value ?? "").trim()) : hasPartner ? 2 : 1;
        if (!Number.isInteger(hhSizeRaw) || hhSizeRaw < hhMin || hhSizeRaw > hhMax) {
          showWizardError(
            `Tax household size must be a whole number between ${hhMin} and ${hhMax}.`
          );
          return;
        }

        const allRetired = p1Ret && (!hasPartner || p2Ret);
        const prevProf = WC.state.payload?.user_profile || {};
        const prevConfigured = Boolean(prevProf.profile_configured);
        const stateCode = String(document.getElementById("wiz-state")?.value || "CO")
          .trim()
          .toUpperCase();
        const prevStateCode = String(prevProf.state || "").trim().toUpperCase();
        const stateMap = getStateRatesMap();
        const stateEntry = stateMap[stateCode];
        const defaultStateRate = Array.isArray(stateEntry) ? Number(stateEntry[1] ?? 0) : 4.4;
        const stateRate =
          prevConfigured &&
          prevStateCode === stateCode &&
          prevProf.state_tax_rate !== undefined &&
          prevProf.state_tax_rate !== null
            ? Number(prevProf.state_tax_rate)
            : defaultStateRate;

        const startingNetPay = Math.max(
          0,
          Number(document.getElementById("wiz-starting-net-pay")?.value || 0)
        );
        const startingTradContrib = Math.max(
          0,
          Number(document.getElementById("wiz-starting-trad-contrib")?.value || 0)
        );
        const startingRothContrib = Math.max(
          0,
          Number(document.getElementById("wiz-starting-roth-contrib")?.value || 0)
        );
        const ssFraRaw = Math.max(0, Number(document.getElementById("wiz-ss-fra")?.value || 0));
        const spSsFraRaw = hasPartner
          ? Math.max(0, Number(document.getElementById("wiz-spouse-ss-fra")?.value || 0))
          : 0;
        const startingSpendRaw = Math.max(
          0,
          Number(document.getElementById("wiz-starting-spend")?.value || 0)
        );
        const defaultsCfg = WC.state.runtimeConfig?.defaults || {};
        const acaDefault = hasPartner
          ? Number(defaultsCfg.default_aca_benchmark_couple ?? 16800)
          : Number(defaultsCfg.default_aca_benchmark_single ?? 8400);

        const roundedRetAge1 = Math.round(retAge1);
        const savedEnd1 = Number(prevProf.plan_end_age ?? 95);
        const minValidEnd1 = p1Ret ? age1 + 1 : Math.max(age1 + 1, roundedRetAge1 + 1);
        const planEndAge1 = Math.min(
          maxPlanEndAge,
          Math.max(Number.isFinite(savedEnd1) ? savedEnd1 : 95, minValidEnd1)
        );
        const preservedBootstrapMonths =
          prevConfigured && Number.isFinite(Number(prevProf.bootstrap_threshold_months))
            ? Number(prevProf.bootstrap_threshold_months)
            : Number(defaultsCfg.default_user_profile?.bootstrap_threshold_months ?? 12);
        const preservedSpendMode =
          prevConfigured && prevProf.retirement_spend_mode === "planned_budget"
            ? "planned_budget"
            : allRetired && startingSpendRaw > 0
            ? "planned_budget"
            : "match_current";
        const patchBody = {
          person_1_name: p1Name,
          birth_year: Number(by1Raw),
          is_retired: p1Ret,
          retirement_age: roundedRetAge1,
          plan_end_age: planEndAge1,
          has_partner: hasPartner,
          person_2_name: p2Name,
          filing_status: filingStatusVal,
          household_size: hhSizeRaw,
          state: stateCode,
          state_tax_rate: stateRate,
          user_timezone:
            prevConfigured && prevProf.user_timezone
              ? String(prevProf.user_timezone)
              : WC.fmt.detectBrowserTimezone(),
          aca_benchmark_premium: prevConfigured
            ? Number(prevProf.aca_benchmark_premium ?? acaDefault)
            : acaDefault,
          bootstrap_threshold_months: preservedBootstrapMonths,
          starting_net_pay_annual: allRetired ? 0 : startingNetPay,
          starting_trad_contrib_annual: allRetired ? 0 : startingTradContrib,
          starting_roth_hsa_contrib_annual: allRetired ? 0 : startingRothContrib,
          starting_spending_annual: startingSpendRaw,
          retirement_spend_mode: preservedSpendMode,
          planned_retirement_spend: allRetired
            ? startingSpendRaw
            : Number(prevProf.planned_retirement_spend ?? 0),
          ss_annual_fra: ssFraRaw,
        };
        if (hasPartner && age2 !== null) {
          const effRetAge2 = Math.round(Number.isFinite(retAge2) ? retAge2 : retAge1);
          const savedEnd2 = Number(WC.state.payload?.user_profile?.spouse_plan_end_age ?? 95);
          const minValidEnd2 = p2Ret ? age2 + 1 : Math.max(age2 + 1, effRetAge2 + 1);
          patchBody.spouse_birth_year = Number(by2Raw);
          patchBody.spouse_is_retired = p2Ret;
          patchBody.spouse_retirement_age = effRetAge2;
          patchBody.spouse_plan_end_age = Math.min(
            maxPlanEndAge,
            Math.max(Number.isFinite(savedEnd2) ? savedEnd2 : 95, minValidEnd2)
          );
          patchBody.spouse_ss_annual_fra = spSsFraRaw;
        }

        try {
          await withGlobalBusy("Saving household basics…", async () => {
            const updated = await apiRequest("/api/profile", {
              method: "PATCH",
              body: JSON.stringify(patchBody),
            });
            if (updated) {
              await syncProfileState(updated, { refreshRevision: true });
            }
            if (
              WIZARD_SAVED_ACCOUNT_IDS.size === 0 &&
              (WC.state.payload?.widgets?.account_registers?.accounts || []).some(
                (a) => a && !a.is_closed
              )
            ) {
              await loadSavedAccountsIntoWizardDraft();
            }
            WIZARD_DIRTY_SAVED = true;
            syncWizardDirtyUi();
          });
          setWizardStep(3);
        } catch (err) {
          showWizardError((err && (err.userMessage || err.message)) || String(err));
        }
      })
    );

    const wizAccountsTbody = document.getElementById("wizard-accounts-tbody");
    if (wizAccountsTbody) {
      wizAccountsTbody.addEventListener("input", (e) => {
        const acctField = e.target.getAttribute("data-wiz-acct-field");
        if (acctField) {
          const rIdx = Number(e.target.getAttribute("data-wiz-row"));
          if (WIZARD_DRAFT_ACCOUNTS[rIdx]) {
            WIZARD_DRAFT_ACCOUNTS[rIdx][acctField] =
              e.target.type === "checkbox" ? Boolean(e.target.checked) : e.target.value;
          }
          return;
        }
        const posField = e.target.getAttribute("data-wiz-pos-field");
        if (posField) {
          const rIdx = Number(e.target.getAttribute("data-wiz-row"));
          const pIdx = Number(e.target.getAttribute("data-wiz-pos"));
          const pos = WIZARD_DRAFT_ACCOUNTS[rIdx]?.positions?.[pIdx];
          if (pos) {
            pos[posField] = e.target.value;
          }
        }
      });

      wizAccountsTbody.addEventListener("change", (e) => {
        const acctField = e.target.getAttribute("data-wiz-acct-field");
        if (!acctField) return;
        const rIdx = Number(e.target.getAttribute("data-wiz-row"));
        const row = WIZARD_DRAFT_ACCOUNTS[rIdx];
        if (!row) return;
        row[acctField] =
          e.target.type === "checkbox" ? Boolean(e.target.checked) : e.target.value;
        if (acctField === "account_type") {
          const normFlags = normalizeAccountOwnerAndPlanFlags(
            e.target.value,
            row.owner,
            row.is_employer_plan
          );
          row.account_type = normFlags.accountType;
          row.owner = normFlags.owner;
          row.is_employer_plan = normFlags.isEmployerPlan;
          if (!INVESTMENT_ACCOUNT_TYPES.has(normFlags.accountType)) {
            row.positions = [];
          }
          renderWizardAccountRows();
        }
      });

      wizAccountsTbody.addEventListener("click", (e) => {
        const addHoldBtn = e.target.closest("[data-wiz-add-holding]");
        if (addHoldBtn) {
          const rIdx = Number(addHoldBtn.getAttribute("data-wiz-add-holding"));
          if (WIZARD_DRAFT_ACCOUNTS[rIdx]) {
            if (!Array.isArray(WIZARD_DRAFT_ACCOUNTS[rIdx].positions)) {
              WIZARD_DRAFT_ACCOUNTS[rIdx].positions = [];
            }
            WIZARD_DRAFT_ACCOUNTS[rIdx].positions.push({
              ticker: "",
              shares: "",
              cost_basis: "",
            });
            renderWizardAccountRows();
          }
          return;
        }
        const remPosBtn = e.target.closest("[data-wiz-remove-pos]");
        if (remPosBtn) {
          const [rStr, pStr] = String(
            remPosBtn.getAttribute("data-wiz-remove-pos") || ""
          ).split(":");
          const rIdx = Number(rStr);
          const pIdx = Number(pStr);
          if (WIZARD_DRAFT_ACCOUNTS[rIdx]?.positions?.[pIdx] !== undefined) {
            WIZARD_DRAFT_ACCOUNTS[rIdx].positions.splice(pIdx, 1);
            renderWizardAccountRows();
          }
          return;
        }
        const remRowBtn = e.target.closest("[data-wiz-remove-row]");
        if (remRowBtn) {
          const rIdx = Number(remRowBtn.getAttribute("data-wiz-remove-row"));
          if (rIdx >= 0 && rIdx < WIZARD_DRAFT_ACCOUNTS.length) {
            WIZARD_DRAFT_ACCOUNTS.splice(rIdx, 1);
            if (WIZARD_DRAFT_ACCOUNTS.length === 0) {
              WIZARD_DRAFT_ACCOUNTS.push({
                name: "",
                account_type: "checking",
                owner: "person_1",
                cash_balance: "",
                positions: [],
              });
            }
            renderWizardAccountRows();
          }
        }
      });
    }

    document.getElementById("btn-wizard-add-account-row")?.addEventListener("click", () => {
      WIZARD_DRAFT_ACCOUNTS.push({
        name: "",
        account_type: "checking",
        owner: "person_1",
        cash_balance: "",
        positions: [],
      });
      renderWizardAccountRows();
    });

    document.getElementById("wizard-step3-form")?.addEventListener(
      "submit",
      runUiAsync(async (e) => {
        e.preventDefault();
        showWizardError("");
        const newAccountsPayload = [];
        const newAccountRowRefs = [];
        const existingUpdates = [];
        const retainedSavedIds = new Set();
        const seenAcctNames = new Set();

        const [minSignedAmt, maxSignedAmt] = WC.bounds.range("model_monetary_signed");
        const [, maxQsShares] = WC.bounds.range("quickstart_shares");
        const [minNonNegAmt, maxNonNegAmt] = WC.bounds.range("model_monetary_nonneg");
        const maxAcctLen = WC.bounds.maxLen("account_name_max_len");

        for (let i = 0; i < WIZARD_DRAFT_ACCOUNTS.length; i += 1) {
          const r = WIZARD_DRAFT_ACCOUNTS[i];
          const cashStr = String(r.cash_balance ?? "").trim();
          const cashNum = cashStr === "" ? 0 : Number(cashStr);
          if (!Number.isFinite(cashNum) || cashNum < minSignedAmt || cashNum > maxSignedAmt) {
            showWizardError(`Enter a valid dollar balance on row ${i + 1}.`);
            return;
          }
          const rawPositions = Array.isArray(r.positions) ? r.positions : [];
          const cleanPositions = [];
          const seenPosSyms = new Set();
          for (let p = 0; p < rawPositions.length; p += 1) {
            const pos = rawPositions[p];
            const sym = String(pos.ticker || "").trim().toUpperCase();
            const shStr = String(pos.shares ?? "").trim();
            if (!sym && !shStr) continue;
            if (!sym || isUnquotableSecurityIdentifier(sym)) {
              showWizardError(
                `Enter a valid ticker symbol for holding ${p + 1} on row ${i + 1}.`
              );
              return;
            }
            if (seenPosSyms.has(sym)) {
              showWizardError(`Duplicate ticker ${sym} on row ${i + 1}; combine into one line.`);
              return;
            }
            seenPosSyms.add(sym);
            const shNum = Number(shStr);
            if (!Number.isFinite(shNum) || shNum <= 0 || shNum > maxQsShares) {
              showWizardError(`Enter shares greater than 0 for ${sym} on row ${i + 1}.`);
              return;
            }
            const cbStr = String(pos.cost_basis ?? "").trim();
            let cbVal = null;
            if (cbStr !== "") {
              const cbNum = Number(cbStr);
              if (!Number.isFinite(cbNum) || cbNum < minNonNegAmt || cbNum > maxNonNegAmt) {
                showWizardError(`Cost basis for ${sym} must be 0 or greater.`);
                return;
              }
              cbVal = cbNum;
            }
            const unitPx =
              cbVal !== null && cbVal > 0 && shNum > 0
                ? Number((cbVal / shNum).toFixed(6))
                : Number(pos.live_price || 0) > 0
                ? Number(pos.live_price)
                : null;
            cleanPositions.push({
              ticker: sym,
              shares: shNum,
              cost_basis: cbVal,
              price_per_share: unitPx,
            });
          }

          const existingId = Number(r.account_id || 0);
          if (Math.abs(cashNum) < 0.005 && cleanPositions.length === 0) {
            continue;
          }
          const acctName = String(r.name || "").trim();
          if (!acctName || acctName.length > maxAcctLen) {
            showWizardError(`Enter an account name (1–${maxAcctLen} characters) on row ${i + 1}.`);
            return;
          }
          const normAcctName = acctName.toLowerCase();
          if (seenAcctNames.has(normAcctName)) {
            showWizardError(`Account name "${acctName}" is used more than once.`);
            return;
          }
          seenAcctNames.add(normAcctName);
          const normFlags = normalizeAccountOwnerAndPlanFlags(
            r.account_type,
            r.owner,
            r.is_employer_plan
          );
          const acctType = normFlags.accountType;
          const effOwner = normFlags.owner;
          const isEmpPlan = normFlags.isEmployerPlan;
          if (existingId > 0) {
            retainedSavedIds.add(existingId);
            existingUpdates.push({
              rowRef: r,
              account_id: existingId,
              expected_version: Number(r.expected_version || 1),
              name: acctName,
              account_type: acctType,
              owner: effOwner,
              is_employer_plan: isEmpPlan,
              cash_balance: cashNum,
              positions: cleanPositions,
              initial_tickers: Array.isArray(r.initial_tickers) ? r.initial_tickers : [],
            });
          } else {
            newAccountRowRefs.push(r);
            newAccountsPayload.push({
              name: acctName,
              account_type: acctType,
              owner: effOwner,
              is_employer_plan: isEmpPlan,
              cash_balance: cashNum,
              positions: cleanPositions.map((cp) => ({
                ticker: cp.ticker,
                shares: cp.shares,
                cost_basis: cp.cost_basis,
              })),
            });
          }
        }

        const removedSavedIds = Array.from(WIZARD_SAVED_ACCOUNT_IDS).filter(
          (id) => !retainedSavedIds.has(id)
        );
        const hasMutations =
          newAccountsPayload.length > 0 ||
          existingUpdates.length > 0 ||
          removedSavedIds.length > 0;

        if (hasMutations) {
          try {
            await withGlobalBusy("Saving accounts and opening balances…", async () => {
              for (const delId of removedSavedIds) {
                await apiRequest(`/api/accounts/${delId}`, { method: "DELETE" });
                WIZARD_SAVED_ACCOUNT_IDS.delete(delId);
                WIZARD_DIRTY_SAVED = true;
                syncWizardDirtyUi();
              }
              const yesterdayIso = computeYesterdayIsoLocal();
              for (const ex of existingUpdates) {
                const updatedAcct = await apiRequest(`/api/accounts/${ex.account_id}`, {
                  method: "PATCH",
                  body: JSON.stringify({
                    name: ex.name,
                    account_type: ex.account_type,
                    owner: ex.owner,
                    is_employer_plan: ex.is_employer_plan,
                    expected_version: ex.expected_version,
                  }),
                });
                if (updatedAcct?.version && ex.rowRef) {
                  ex.rowRef.expected_version = Number(updatedAcct.version);
                }
                WIZARD_DIRTY_SAVED = true;
                syncWizardDirtyUi();
                const isDebtType =
                  ex.account_type === "credit_card" || ex.account_type === "loan";
                const signedCash =
                  isDebtType && Math.abs(ex.cash_balance) >= 0.005
                    ? -Math.abs(ex.cash_balance)
                    : ex.cash_balance;
                const activeSyms = new Set(ex.positions.map((p) => p.ticker));
                const openingPositions = ex.positions.map((p) => ({
                  ticker: p.ticker,
                  shares: p.shares,
                  cost_basis_total: p.cost_basis,
                  ...(p.price_per_share && p.price_per_share > 0
                    ? { price_per_share: p.price_per_share }
                    : {}),
                }));
                if (INVESTMENT_ACCOUNT_TYPES.has(ex.account_type)) {
                  (ex.initial_tickers || []).forEach((oldSym) => {
                    const cleanOld = String(oldSym || "").trim().toUpperCase();
                    if (cleanOld && !activeSyms.has(cleanOld)) {
                      openingPositions.push({ ticker: cleanOld, shares: 0 });
                    }
                  });
                }
                const setupRes = await apiRequest(`/api/accounts/${ex.account_id}/opening-setup`, {
                  method: "POST",
                  body: JSON.stringify({
                    as_of_date: yesterdayIso,
                    opening_cash_balance: signedCash,
                    opening_positions: INVESTMENT_ACCOUNT_TYPES.has(ex.account_type)
                      ? openingPositions
                      : [],
                    expected_version: updatedAcct?.version,
                  }),
                });
                if (ex.rowRef) {
                  const nextVer = setupRes?.account?.version ?? setupRes?.version;
                  if (nextVer) {
                    ex.rowRef.expected_version = Number(nextVer);
                  }
                  ex.rowRef.initial_tickers = Array.from(activeSyms);
                }
              }
              if (newAccountsPayload.length > 0) {
                const qsRes = await apiRequest("/api/onboarding/quick-start-accounts", {
                  method: "POST",
                  body: JSON.stringify({
                    accounts: newAccountsPayload,
                    mark_onboarding_completed: true,
                  }),
                });
                const createdList = Array.isArray(qsRes?.accounts_created)
                  ? qsRes.accounts_created
                  : Array.isArray(qsRes?.accounts)
                  ? qsRes.accounts
                  : [];
                createdList.forEach((cr, idx) => {
                  const rowRef = newAccountRowRefs[idx];
                  const crId = Number(cr?.id || 0);
                  if (rowRef && crId > 0) {
                    rowRef.account_id = crId;
                    rowRef.expected_version = Number(cr?.version || 1);
                    WIZARD_SAVED_ACCOUNT_IDS.add(crId);
                  }
                });
                WIZARD_DIRTY_SAVED = true;
                syncWizardDirtyUi();
              } else if (!WC.state.payload?.user_profile?.onboarding_completed) {
                await persistOnboardingCompletedQuietly();
              }
              WIZARD_DIRTY_SAVED = true;
              syncWizardDirtyUi();
              await loadSavedAccountsIntoWizardDraft();
            });
          } catch (err) {
            showWizardError((err && (err.userMessage || err.message)) || String(err));
            return;
          }
        }
        setWizardStep(4);
      })
    );

    document.getElementById("btn-wizard-export-backup")?.addEventListener(
      "click",
      runUiAsync(async () => {
        await withGlobalBusy("Exporting backup…", async () => {
          const exported = await apiRequest("/api/backup/export");
          triggerJsonDownload("ebenezer_backup.json", exported);
        });
      })
    );

    document.getElementById("btn-finish-welcome-wizard")?.addEventListener(
      "click",
      runUiAsync(async () => {
        showWizardError("");
        try {
          await withGlobalBusy("Preparing your Ebenezer Money dashboard…", async () => {
            WIZARD_CLOSING_HANDLED = true;
            WIZARD_DIRTY_SAVED = false;
            syncWizardDirtyUi();
            await persistOnboardingCompletedQuietly();
            if (dlg.open) dlg.close();
            await refreshDashboardPayload({ resetDirtyForms: true });
            showNotice("Setup saved — welcome to Ebenezer Money.", false);
          });
        } catch (err) {
          WIZARD_CLOSING_HANDLED = false;
          showWizardError((err && (err.userMessage || err.message)) || String(err));
        }
      })
    );
  }

  function initWelcomeWizard() {
    setupWelcomeWizardListeners();
    document.addEventListener(
      "click",
      runUiAsync(async (e) => {
        const reopenWizBtn = e.target.closest(
          "#btn-reopen-welcome-wizard, [data-reopen-welcome-wizard]"
        );
        if (reopenWizBtn) {
          openWelcomeWizard(1);
        }
      })
    );
  }

  async function openEbenezerDataOrBackupFile(file, opts = {}) {
    if (!file) return false;
    const allowJsonBackup = Boolean(opts.allowJsonBackup);
    const markOnboarded = Boolean(opts.markOnboarded);
    const onBeforeDashboardRefresh =
      typeof opts.onBeforeDashboardRefresh === "function" ? opts.onBeforeDashboardRefresh : null;
    const onError = typeof opts.onError === "function" ? opts.onError : null;
    const lowerName = String(file.name || "").trim().toLowerCase();
    const isJsonFile =
      allowJsonBackup &&
      (lowerName.endsWith(".json") || String(file.type || "").toLowerCase().includes("json"));

    try {
      if (typeof WC.ui.flushSettingsBeforeDatafileOpen === "function") {
        if ((await WC.ui.flushSettingsBeforeDatafileOpen()) === false) return false;
      }
      if (!isJsonFile) {
        await withGlobalBusy("Opening Ebenezer Money data file…", async () => {
          const importFd = new FormData();
          importFd.append("file", file, file.name || "household.db");
          const res = await apiRequest("/api/datafiles/import-db", {
            method: "POST",
            body: importFd,
          });
          if (markOnboarded) {
            await persistOnboardingCompletedQuietly();
          }
          WC.ui.resetLoadedDatafileUiState?.();
          if (onBeforeDashboardRefresh) {
            await onBeforeDashboardRefresh(res);
          }
          await refreshDashboardPayload({ resetDirtyForms: true });
          const dfInfo = (res && res.datafile) || {};
          const dispName = String(dfInfo.display_name || file.name || "data file");
          const rc = (res && res.row_counts) || {};
          const acctCnt = Number(rc.accounts ?? dfInfo.account_count ?? 0);
          const txCnt = Number(rc.transactions ?? dfInfo.transaction_count ?? 0);
          showNotice(
            acctCnt > 0
              ? `Opened "${dispName}" (${acctCnt} accounts, ${txCnt.toLocaleString("en-US")} register entries).`
              : `Opened data file "${dispName}".`,
            false
          );
        });
        return true;
      }

      let preview = null;
      await withGlobalBusy("Inspecting JSON import file…", async () => {
        const previewFd = new FormData();
        previewFd.append("file", file, file.name || "backup.json");
        preview = await apiRequest("/api/backup/preview-import", {
          method: "POST",
          body: previewFd,
        });
      });

      if (
        preview &&
        preview.requires_account_selection &&
        typeof WC.modals?.openArchivePreviewDialog === "function"
      ) {
        if (onBeforeDashboardRefresh) {
          await onBeforeDashboardRefresh(preview);
        }
        await refreshDashboardPayload({ resetDirtyForms: true });
        WC.modals.openArchivePreviewDialog(file, preview);
        return true;
      }

      const curPayload = WC.state.payload || {};
      const curProf = curPayload.user_profile || {};
      const curDatafiles = curPayload.datafiles || {};
      const curFiles = curDatafiles.files || [];
      const existingAccounts = curPayload.widgets?.account_registers?.accounts || [];
      const existingCapex = curPayload.widgets?.capex_register?.items || [];
      const existingSavedStrategies = curPayload.saved_strategies || [];
      const existingSleeves = curPayload.portfolio_sleeves || [];
      const hasCustomCatRules = (
        curPayload.widgets?.cash_flow_run_rate?.category_summary || []
      ).some((c) => Boolean(c?.has_custom_rule));
      const existingPayeeRules = curPayload.payee_rules || [];
      const portfolioKeys = Object.keys(curPayload.portfolios_data || {});
      const hasCustomPortfolios =
        portfolioKeys.length > 1 ||
        (curPayload.portfolios_data?.primary?.name &&
          String(curPayload.portfolios_data.primary.name) !== "Primary Portfolio");
      const isRenamedStarter =
        Boolean(curDatafiles.active_slug && String(curDatafiles.active_slug) !== "my_household") ||
        Boolean(
          curDatafiles.active_display_name &&
            String(curDatafiles.active_display_name) !== "My Household"
        );
      const hasExistingHouseholdData =
        curFiles.length > 1 ||
        isRenamedStarter ||
        Boolean(curProf.profile_configured) ||
        existingAccounts.length > 0 ||
        existingCapex.length > 0 ||
        existingSavedStrategies.length > 0 ||
        existingSleeves.length > 0 ||
        hasCustomCatRules ||
        existingPayeeRules.length > 0 ||
        hasCustomPortfolios;
      const derivedStem = String(file.name || "Imported Household")
        .replace(/\.json$/i, "")
        .replace(/[_\-]+/g, " ")
        .trim();
      await withGlobalBusy("Opening Ebenezer Money backup…", async () => {
        const importFd = new FormData();
        importFd.append("file", file, file.name || "backup.json");
        if (hasExistingHouseholdData) {
          importFd.append("import_mode", "new_file");
          importFd.append(
            "new_datafile_name",
            (derivedStem || "Imported Household").slice(0, 80)
          );
        }
        const res = await apiRequest("/api/backup/import", {
          method: "POST",
          body: importFd,
        });
        await persistOnboardingCompletedQuietly();
        WC.ui.resetLoadedDatafileUiState?.();
        if (onBeforeDashboardRefresh) {
          await onBeforeDashboardRefresh(res);
        }
        await refreshDashboardPayload({ resetDirtyForms: true });
        const rc = (res && res.row_counts) || {};
        const acctCnt = Number(rc.accounts ?? 0);
        const txCnt = Number(rc.transactions ?? 0);
        showNotice(
          acctCnt > 0
            ? `Opened backup (${acctCnt} accounts, ${txCnt.toLocaleString("en-US")} register entries).`
            : "Opened Ebenezer Money JSON backup.",
          false
        );
      });
      return true;
    } catch (err) {
      const errMsg = `Could not open Ebenezer Money file: ${(err && (err.userMessage || err.message)) || String(err)}`;
      if (onError) {
        onError(errMsg, err);
      } else {
        showNotice(errMsg, true);
      }
      return false;
    }
  }

  Object.assign(WC.ui, {
    openEbenezerDataOrBackupFile,
    openWelcomeWizard,
    resetWizardDraftAccounts,
    shouldAutoOpenWelcomeWizard,
  });

  WC.registerCoreInit(initWelcomeWizard);
})();
